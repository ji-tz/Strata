#pragma once

#include "strata/core/conversation_file.hpp"
#include "strata/core/unified_session_cache.hpp"
#include <bit>
#include <cmath>

namespace strata::program {

// Only the host layout crosses the UCE boundary. No device handles, DMA
// tokens, allocator pointers or process-local VRAM tags are serialized.
struct QwenSnapshot {
    using Image = core::SavedConversation;
    using Check = core::ConversationCheckpoint;
    using Bytes = std::vector<uint8_t>;
    using Chunk = std::pair<const uint8_t*, size_t>;
    Image keys;
    Bytes layout;
    size_t payload = 0;

    size_t metadata() const { return sizeof(*this) + layout.capacity() + keys.bytes(); }

    // Make the layout and gather the source ranges without copying the KV.
    // The source owns these pointers until UCE finishes synchronous capture.
    struct Encoder {
        QwenSnapshot& index;
        std::vector<Chunk>& chunks;

        void number(uint64_t n) {
            const auto* p = reinterpret_cast<const uint8_t*>(&n);
            index.layout.insert(index.layout.end(), p, p + sizeof(n));
        }
        void range(const uint8_t* p, size_t n) {
            if (n > SIZE_MAX - index.payload) throw std::length_error("Qwen snapshot too large");
            if (n) chunks.emplace_back(p, n);
            index.payload += n;
        }
        void blob(const Bytes& data) {
            number(data.size());
            range(data.data(), data.size());
        }
        void checkpoint(const Check& c) {
            number(c.ids.size());
            const auto* p = reinterpret_cast<const uint8_t*>(c.ids.data());
            if (!c.ids.empty()) index.layout.insert(index.layout.end(), p, p + c.ids.size() * sizeof(int32_t));
            number(c.imgs.size());
            for (auto k : c.imgs) { number(k.start); number(k.hash); }
            number(c.used);
            number(c.plan.chunk); number(c.plan.from); number(c.plan.to); number(c.plan.lend);
            number(std::bit_cast<uint64_t>(c.plan.pipe));
            number(c.plan.single | (c.plan.chunked << 1) | (c.pinned << 2));
            blob(core::ckpt_gdn(c)); blob(core::ckpt_ple(c)); blob(core::ckpt_tails(c));
            blob(core::ckpt_dead(c)); blob(core::ckpt_block_pos(c));
        }
        bool stage(const Image& s) {
            for (auto n : s.geometry) number(n);
            number(s.layer_lo); number(s.layer_hi); number(s.cvec);
#ifdef STRATA_WITH_LOOP
            number(s.loop_key);
#else
            number(0);
#endif
            if (!s.live.stage_parts.empty()) return false;
            checkpoint(s.live);
            number(s.checkpoints.size());
            for (const auto& c : s.checkpoints) {
                if (!c.stage_parts.empty()) return false;
                checkpoint(c);
            }
            number(s.kv.size());
            for (const auto& k : s.kv) {
                number(k.format); number(k.cells); number(k.heads); number(k.head_dim);
                number(k.page_size); number(k.pooled_rows); number(k.idx_dim);
                for (const auto* b : {&k.k, &k.v, &k.k_scale, &k.v_scale, &k.pooled}) {
                    number(b->size());
                    if (!b->visit(0, b->size(), [&](const uint8_t* p, size_t n, size_t) {
                        range(p, n);
                        return true;
                    })) return false;
                }
            }
            return true;
        }
    };

    // A null payload reads only the index. Bound every count by the
    // remaining layout or payload before allocating any snapshot storage.
    struct Decoder {
        const QwenSnapshot& index;
        const uint8_t* data;
        size_t pos = 0, offset = 0;
        struct Invalid {};
        uint64_t number() {
            if (index.layout.size() - pos < 8) throw Invalid{};
            uint64_t n;
            std::memcpy(&n, index.layout.data() + pos, 8);
            pos += 8;
            return n;
        }
        size_t count(size_t width) {
            const auto n = number();
            if (n > (index.layout.size() - pos) / width) throw Invalid{};
            return n;
        }
        size_t length() {
            const auto n = number();
            if (n > index.payload - offset) throw Invalid{};
            return n;
        }
        void checkpoint(Check& c) {
            c.ids.resize(count(4));
            if (!c.ids.empty()) std::memcpy(c.ids.data(), index.layout.data() + pos, c.ids.size() * 4);
            pos += c.ids.size() * 4;
            c.imgs.resize(count(16));
            for (auto& k : c.imgs) { k.start = number(); k.hash = number(); }
            c.used = number();
            c.plan.chunk = number(); c.plan.from = number(); c.plan.to = number(); c.plan.lend = number();
            c.plan.pipe = std::bit_cast<double>(number());
            const auto flags = number();
            if (flags > 7 || c.plan.chunk < 0 || !std::isfinite(c.plan.pipe)) throw Invalid{};
            c.plan.single = flags & 1; c.plan.chunked = flags & 2; c.pinned = flags & 4;
            for (auto* b : {&c.gdn, &c.ple, &c.tails, &c.dead, &c.block_pos}) {
                const auto n = length();
                if (data) b->assign(data + offset, data + offset + n);
                offset += n;
            }
        }
        void stage(Image& s) {
            for (auto& n : s.geometry) n = number();
            s.layer_lo = number(); s.layer_hi = number();
            const auto cvec = number(), loop = number();
            if (cvec > 1) throw Invalid{};
            s.cvec = cvec;
#ifdef STRATA_WITH_LOOP
            s.loop_key = loop;
#else
            if (loop) throw Invalid{};
#endif
            checkpoint(s.live);
            s.checkpoints.resize(count(14 * 8));
            for (auto& c : s.checkpoints) checkpoint(c);
            s.kv.resize(count(12 * 8));
            for (auto& k : s.kv) {
                k.format = number(); k.cells = number(); k.heads = number(); k.head_dim = number();
                k.page_size = number(); k.pooled_rows = number(); k.idx_dim = number();
                for (auto* b : {&k.k, &k.v, &k.k_scale, &k.v_scale, &k.pooled}) {
                    const auto n = length();
                    if (data) {
                        b->resize_for_overwrite(n);
                        if (!b->visit(0, n, [&](uint8_t* p, size_t len, size_t at) {
                            std::memcpy(p, data + offset + at, len);
                            return true;
                        })) throw Invalid{};
                    }
                    offset += n;
                }
            }
        }
    };

    bool decode(Image& out, const uint8_t* data) const {
        try {
            Decoder in{*this, data};
            Image image;
            const auto later = in.count(22 * 8);
            in.stage(image);
            if (image.live.ids.empty()) return false;
            image.stage_images.resize(later);
            int64_t end = image.layer_hi;
            for (auto& part : image.stage_images) {
                in.stage(part);
                if (part.layer_lo != end || part.layer_hi <= end || part.geometry != image.geometry ||
                    part.cvec != image.cvec || part.live.ids != image.live.ids || part.live.imgs != image.live.imgs ||
#ifdef STRATA_WITH_LOOP
                    part.loop_key != image.loop_key ||
#endif
                    part.checkpoints.size() != image.checkpoints.size()) return false;
                for (size_t i = 0; i < part.checkpoints.size(); ++i)
                    if (part.checkpoints[i].ids != image.checkpoints[i].ids ||
                        part.checkpoints[i].imgs != image.checkpoints[i].imgs) return false;
                end = part.layer_hi;
            }
            if (in.pos != layout.size() || in.offset != payload) return false;
            if (!data) {
                std::vector<Image>().swap(image.stage_images);
                std::vector<core::ConversationKv>().swap(image.kv);
            }
            out = std::move(image);
            return true;
        } catch (const Decoder::Invalid&) { return false; }
    }

    bool describe(const Image& s, std::vector<Chunk>& chunks) {
        Encoder writer{*this, chunks};
        writer.number(s.stage_images.size());
        if (!writer.stage(s)) return false;
        for (const auto& part : s.stage_images)
            if (!part.stage_images.empty() || !writer.stage(part)) return false;
        return payload && decode(keys, nullptr);
    }
};
} // namespace strata::program
