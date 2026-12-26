#pragma once

#include "models/mistral5/executor.h"
#include "core/device.h"
#include "core/device_buffer.h"
#include "core/growable_region.h"
#include "core/image_blocks.h"
#include "core/sealed_kv.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace ninfer::models::mistral5 {

// Sequence-owned device state and the cache geometry shared by the executor.
// A sequence's attention caches, each layer's rows for every position of the context: owned whole,
// or, beside an elastic expert cache, a growable region whose rows are backed only as far as the
// sequence has reached (Core::back), so that the expert cache holds the rest of the device until
// then.
struct Caches {
    DeviceBuffer owned;
    GrowableRegion region;
    void* p = nullptr;
    std::size_t bytes = 0;
    std::uint32_t backed = 0; // positions backed in every layer
};

struct Sequence {
    std::uint32_t position{};
    std::uint32_t proposed{};
    std::size_t trail_offset{};
    Caches kv;
    DeviceBuffer recurrence, checkpoint, image;
    // Banned words (Options::holds): the state after the first `held_at` tokens, where a hold
    // began; hold_wanted, the position whose state the round that commit() keeps is to leave there.
    DeviceBuffer held;
    std::optional<std::uint32_t> held_at, hold_wanted;
    // A sealed cache's edge store, Core::edge_slot a layer, the checkpoint's and, with holds, the
    // one where the hold began. Pages [1, sealed) of every target layer are sealed, and pages
    // [1, checkpoint_sealed) of the checkpoint's.
    DeviceBuffer edges, checkpoint_edges, held_edges;
    std::uint32_t sealed = 0, checkpoint_sealed = 0;
    std::vector<qwen3_5::VisionItem> items;
    std::vector<std::shared_ptr<const qwen3_5::PreparedMediaPayload>> payloads;
    std::size_t next_image = 0;
    bool encoded           = false;
    std::optional<CudaEventTimer> vision_timer;
    double prior_vision_ms = 0;
    bool timed             = false;
    bool steered           = false; // a nonzero scale of Executor::set_lora
    std::array<std::uint64_t, 2> lora{};
};


struct CacheLayout {
    const Model& model;
    Options options;
    cudaStream_t stream;

    CacheLayout(const Model& m, Options opt, cudaStream_t s)
        : model(m), options(std::move(opt)), stream(s) {}

    // Sealed-cache geometry, shared with the executor's page and edge buffers.
    bool sealed_kv = false;
    std::uint32_t context_rows = 0;  // a plane's positions: max_context, to whole pages if sealed
    std::size_t key_row = 0, value_row = 0, edge_slot = 0; // a position's, a layer's edge store

    // The target layers keep their caches in the rows of --kv-dtype (kv_rows.h); the MTP layer,
    // whose keys and values are not rounded, in BF16 rows after them.
    KvForm form(int state) const {
        return model.mtp && state == model.mtp->layer.state ? KvForm::Bf16 : options.kv_form;
    }
    std::size_t row_bytes(int state) const {
        return row_layout(form(state)).bytes +
               (form(state) == KvForm::Index ? key_row + value_row : 0);
    }
    // Calls fn(offset, bytes) for each plane of layer `state`'s cache: its offset in the layer's
    // and the bytes a position takes, of the rows and of a sealed layer's pages of keys and values.
    template <class Fn>
    void each_plane(int state, Fn&& fn) const {
        if (form(state) != KvForm::Index) {
            fn(std::size_t(0), row_bytes(state));
            return;
        }
        constexpr std::size_t index = row_layout(KvForm::Index).bytes;
        fn(std::size_t(0), index);
        fn(index * context_rows, key_row);
        fn((index + key_row) * context_rows, value_row);
    }
    // The bytes of a sequence's edge stores of the sealed layers.
    std::size_t edge_bytes() const {
        std::size_t bytes = 0;
        for (int i = 0; i < model.attention; ++i) {
            if (form(i) == KvForm::Index) { bytes += edge_slot; }
        }
        return bytes;
    }
    // The bytes of a position in the caches of the layers before `state`, of all of them by default.
    std::size_t position_bytes(int state = -1) const {
        std::size_t bytes = 0;
        for (int i = 0; i < (state < 0 ? model.attention : state); ++i) { bytes += row_bytes(i); }
        return bytes;
    }
    // The whole blocks of positions an image at `position` starts with.
    std::uint32_t image_blocks(std::uint32_t position) const {
        return options.image_blocks ? whole_image_blocks(position) : 0;
    }

    void* layer_cache(const Sequence& s, int state) const {
        return static_cast<std::byte*>(s.kv.p) + position_bytes(state) * context_rows;
    }

    // After a call of n positions of `s` from `first`: the pages its chunks of more than
    // kSealedKVStoreColumns tokens sealed, each the pages it completed.
    void sealed_by(Sequence& s, std::uint32_t first, std::uint32_t n) {
        if (!sealed_kv || !n) { return; }
        const std::uint32_t chunk = std::min(n, options.prefill_chunk);
        const std::uint32_t last  = (n - 1) / chunk * chunk;
        if (n - last > std::uint32_t(kSealedKVStoreColumns)) {
            s.sealed = (first + n) / kPagedKVPageSize;
        } else if (last) {
            s.sealed = std::max(s.sealed, (first + last) / kPagedKVPageSize);
        }
    }

};

} // namespace ninfer::models::mistral5
