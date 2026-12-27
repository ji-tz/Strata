#pragma once

#include "strata/program/qwen_stage_spill.hpp"
#include "strata/core/conversation_memory.hpp"

namespace strata::program {

// Qwen owns capture and validation. UCE owns all parked sessions, their
// lifetime, selection, RAM admission, SSD demotion and the disk worker.
class QwenCacheCompat {
    using Image = core::SavedConversation;
    using Check = core::ConversationCheckpoint;
    using Images = std::vector<core::ConversationImageKey>;
    using Tokens = std::vector<int32_t>;
    using State = std::shared_ptr<QwenSnapshot>;
    using Path = std::filesystem::path;
    struct Request {
        const std::vector<int64_t>& prompt;
        const Images& images;
        bool cvec;
        uint64_t loop;
        int64_t floor;
    };
    using Uce = core::UnifiedSessionCache<State, Request>;
    using View = Uce::View;
    using Header = std::array<uint64_t, 7>;
    static constexpr uint64_t magic = 0x31574543554e5751ULL;
    const size_t budget_, slots_, minimum_, floor_;
    size_t disk_ = 0, disk_floor_ = 0;
    core::SegmentPoolBudget* pool_ = nullptr;
    core::ConversationKvReuse reuse_; // active capture scratch only
    core::SpillNamespace space_;
    uint64_t fingerprint_ = 0, serial_ = 0;
    State capture_;
    std::vector<QwenSnapshot::Chunk> chunks_;
    std::optional<Image> restored_;
    Uce uce_;

    static uint64_t mode(const Image& s) {
#ifdef STRATA_WITH_LOOP
        return s.loop_key;
#else
        (void)s;
        return 0;
#endif
    }
    static bool compatible(const Image& s, bool cvec, uint64_t loop) {
        return s.cvec == cvec && mode(s) == loop;
    }
    static bool same(const Check& a, const Check& b) { return a.ids == b.ids && a.imgs == b.imgs; }

    bool admission(size_t need) {
        if (pool_ && (need > budget_ || resident_bytes() > budget_ - need)) pool_->shrink(SIZE_MAX);
        if (need > budget_ || bytes() > budget_ - need) reuse_ = {};
        if (!floor_ || core::conversation_memory_admit(core::available_host_bytes(), need, floor_)) return true;
        if (pool_) pool_->shrink(SIZE_MAX);
        reuse_ = {};
        core::release_free_heap();
        return core::conversation_memory_admit(core::available_host_bytes(), need, floor_);
    }

    Uce::Callbacks callbacks() {
        Uce::Callbacks cb;
        cb.live = [this]() -> View { return capture_ ? View{&capture_->keys.live.ids, capture_} : View{}; };
        cb.match = [](View v, const Request& r) -> size_t {
            const auto& s = v.state->keys;
            if (!compatible(s, r.cvec, r.loop)) return 0;
            int64_t n = core::conversation_prefix(s.live, r.prompt, r.images);
            for (const auto& c : s.checkpoints) n = std::max(n, core::conversation_prefix(c, r.prompt, r.images));
            return n > r.floor ? n : 0;
        };
        cb.same = [](View a, View b) {
            const auto& x = a.state->keys;
            const auto& y = b.state->keys;
            return compatible(x, y.cvec, mode(y)) && x.live.imgs == y.live.imgs &&
                   x.checkpoints.size() == y.checkpoints.size() &&
                   std::equal(x.checkpoints.begin(), x.checkpoints.end(), y.checkpoints.begin(), same);
        };
        cb.measure = [](View v) { return v.state->payload; };
        cb.metadata = [](View v) { return v.state->metadata(); };
        cb.capture = [this](View v, uint8_t* dst) {
            size_t n = 0;
            for (auto [p, len] : chunks_) {
                std::memcpy(dst + n, p, len);
                n += len;
            }
            return n == v.state->payload;
        };
        cb.restore = [this](View v, const uint8_t* src) {
            Image s;
            if (!v.state->decode(s, src)) throw std::runtime_error("invalid Qwen UCE image");
            restored_.emplace(std::move(s));
        };
        return cb;
    }

    // The file is a bounded descriptor followed by exactly one UCE payload.
    // Restart scans never allocate or read KV. The worker owns immutable
    // inputs and publishes only a complete file in our locked namespace.
    static Header header(const QwenSnapshot& s, uint64_t fp) {
        Header h{magic, fp, s.layout.size(), s.payload, core::session_hash64(s.layout.data(), s.layout.size(), fp)};
        h[5] = core::session_hash64(h.data(), 5 * sizeof(uint64_t), 0);
        return h;
    }
    Uce::Backing backing(State s, Path file, bool peer) const {
        auto h = header(*s, fingerprint_);
        Uce::Backing b;
        b.bytes = peer ? 0 : sizeof(h) + h[2] + h[3];
        b.read = [file, h](uint8_t* dst) {
            std::error_code ec;
            if (!std::filesystem::is_regular_file(std::filesystem::symlink_status(file, ec))) return false;
            std::ifstream in(file, std::ios::binary);
            Header saved{};
            if (!in.read(reinterpret_cast<char*>(&saved), sizeof(saved)) ||
                !std::equal(h.begin(), h.begin() + 6, saved.begin())) return false;
            in.seekg(h[2], std::ios::cur);
            return in.read(reinterpret_cast<char*>(dst), h[3]) && in.peek() == EOF &&
                   core::session_hash64(dst, h[3], h[5]) == saved[6];
        };
        if (peer) return b;
        b.write = [file, h, s, floor = disk_floor_](const uint8_t* src) mutable {
            std::error_code ec;
            const auto available = std::filesystem::space(file.parent_path(), ec).available;
            if (ec || available < floor || available - floor < sizeof(h) + h[2] + h[3]) return false;
            auto tmp = file;
            tmp += ".tmp";
            std::filesystem::remove(tmp, ec);
            if (ec) return false;
            std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
            h[6] = core::session_hash64(src, h[3], h[5]);
            out.write(reinterpret_cast<const char*>(h.data()), sizeof(h));
            out.write(reinterpret_cast<const char*>(s->layout.data()), h[2]);
            out.write(reinterpret_cast<const char*>(src), h[3]);
            out.close();
            if (out) std::filesystem::rename(tmp, file, ec);
            if (out && !ec) return true;
            std::filesystem::remove(tmp, ec);
            return false;
        };
        b.remove = [file] {
            std::error_code ec;
            std::filesystem::remove(file, ec);
            return !ec;
        };
        return b;
    }

    void scan(const Path& dir, bool peer) {
        namespace fs = std::filesystem;
        std::error_code ec;
        for (fs::directory_iterator i(dir, ec), end; !ec && i != end; i.increment(ec)) {
            const auto file = i->path();
            if (file.extension() != ".uce" || !fs::is_regular_file(i->symlink_status(ec))) continue;
            const auto bytes = i->file_size(ec);
            if (ec || bytes < sizeof(Header) || bytes > disk_) continue;
            std::ifstream in(file, std::ios::binary);
            Header h{};
            if (!in.read(reinterpret_cast<char*>(&h), sizeof(h)) || h[0] != magic || h[1] != fingerprint_ ||
                h[2] > std::min<size_t>(budget_, 256u << 20) || h[2] > bytes - sizeof(h) ||
                h[3] != bytes - sizeof(h) - h[2] || !h[3] ||
                h[5] != core::session_hash64(h.data(), 5 * sizeof(uint64_t), 0)) continue;
            auto s = std::make_shared<QwenSnapshot>();
            s->layout.resize(h[2]);
            s->payload = h[3];
            if (!in.read(reinterpret_cast<char*>(s->layout.data()), h[2]) ||
                core::session_hash64(s->layout.data(), h[2], fingerprint_) != h[4] ||
                !s->decode(s->keys, nullptr)) continue;
            uce_.adopt({&s->keys.live.ids, s}, s->payload, backing(s, file, peer));
        }
    }

public:
    struct Match {
        Uce::Selection selection;
        int64_t tokens = 0;
        bool live = false, borrow = false;
    };
    QwenCacheCompat(size_t ram, size_t slots, int64_t minimum = 0, size_t floor = 0)
        : budget_(ram), slots_(slots), minimum_(std::max<int64_t>(0, minimum)), floor_(floor),
          uce_(ram, 0, callbacks(), [this](size_t n) { return admission(n); }) {
        uce_.configure(slots, 0, false, {});
    }
    bool enabled() const { return budget_ && slots_; }
    bool persistent() const { return disk_ && space_.persistent(); }
    bool wants(int64_t n) const { return n > 0 && size_t(n) >= minimum_; }
    size_t size() const { return uce_.size(); }
    size_t bytes() const { return uce_.resident() + reuse_.bytes(); }
    size_t disk_bytes() const { return uce_.disk_bytes(); }
    size_t evictions() const { return uce_.evictions(); }
    size_t resident_bytes() const { return bytes() + (pool_ ? pool_->idle_bytes() : 0); }
    void set_pool(core::SegmentPoolBudget* pool) { pool_ = pool; }
    void saw_prompt(int64_t tokens, double ms) { uce_.saw_prompt(tokens, ms); }
    void flush() { uce_.flush(); }
    void shutdown() {
        flush();
        space_.close(); // SYCL and Metal may exit without running destructors.
    }
    size_t clear() {
        const auto n = size();
        reuse_ = {};
        uce_.clear();
        return n;
    }
    bool evict_oldest() { return uce_.reclaim([](View v) { return !v.state->keys.pinned(); }); }
    bool can_fit(size_t n, size_t held) const {
        return held <= budget_ && n <= budget_ - held && bytes() <= budget_ - held - n;
    }
    bool prepare(size_t n) {
        if (!enabled() || (n > budget_ && (!persistent() || n > disk_))) return false;
        while (!admission(n)) {
            if (!evict_oldest()) return false;
            core::release_free_heap();
        }
        return true;
    }

    bool open(const Path& root, uint64_t fp, int64_t mib, size_t floor, bool persist,
              const std::vector<std::string>& peers = {}) {
        if (!enabled() || !mib || root.empty()) return false;
        std::string why;
        fingerprint_ = fp;
        disk_floor_ = floor;
        const Path sub = Path("qwen-uce") / std::to_string(fp);
        if (!space_.open(root / sub, why, nullptr, persist ? &fp : nullptr)) {
            std::fprintf(stderr, "[cache] UCE: %s\n", why.c_str());
            return false;
        }
        std::error_code ec;
        const auto free = std::filesystem::space(space_.dir(), ec).available;
        if (ec) return false;
        disk_ = core::spill_start_cap(free, mib, floor);
        if (!disk_) return false;
        serial_ = std::chrono::steady_clock::now().time_since_epoch().count();
        uce_.configure(slots_, disk_, persistent(), [this](View v) {
            Path file;
            std::error_code error;
            do { file = space_.dir() / (std::to_string(++serial_) + ".uce"); }
            while (std::filesystem::exists(file, error) && !error);
            return error ? Uce::Backing{} : backing(v.state, file, false);
        }, [this](size_t n) { return admission(n); });
        if (persistent()) scan(space_.dir(), false);
        std::fprintf(stderr, "[cache] Qwen UCE: %zu MiB SSD, persistent=%d, adopted=%zu\n",
                     disk_ >> 20, int(persistent()), size());
        if (persist) for (const auto& peer : peers) {
            core::SpillNamespace other;
            if (other.open_readonly(Path(peer) / sub, why, &fp)) scan(other.dir(), true);
        }
        return true;
    }

    template<class Options, class Identity, class Session, class Stages>
    void configure(const Options& o, Identity identity, const Session& first, const Stages& stages,
                   bool draft_first, const std::vector<std::string>& peers = {}) {
        if (!enabled()) return;
        std::fprintf(stderr, "[cache] Qwen UCE: %zu MiB RAM, %zu slots, %zu stages\n",
                     budget_ >> 20, slots_, stages.size() + 1);
        if (!o.conversation_spill_mib) return;
        Path root = o.conversation_spill_dir;
        if (root.empty()) {
            auto p = Path(o.pack).lexically_normal();
            if (p.filename().empty()) p = p.parent_path();
            if (p.parent_path().filename() == "packs") root = p.parent_path().parent_path() / "conversation-spill";
        }
        if (root.empty()) return;
        try {
            core::SessionFileIdentity id{};
            std::string why;
            if (o.conversation_spill_persist && !identity(id, why, {})) {
                std::fprintf(stderr, "[cache] UCE persistence disabled: %s\n", why.c_str());
                return;
            }
            core::SessionIdentityBuilder hash(id.model);
            hash.u64("config", id.config);
            hash.i64("draft-first", draft_first);
            hash.i64("lo", first.layer_lo); hash.i64("hi", first.layer_hi);
            for (const auto& stage : stages) {
                hash.i64("lo", stage->ss.layer_lo); hash.i64("hi", stage->ss.layer_hi);
            }
            open(root, hash.digest(), o.conversation_spill_mib,
                 uint64_t(std::max<int64_t>(0, o.session_min_free_mib)) << 20, o.conversation_spill_persist, peers);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[cache] UCE disk setup: %s\n", e.what());
        }
    }

    bool put(const Image& image, bool persist_live = false) {
        if (!enabled() || !wants(image.live.ids.size())) return false;
        struct Reset {
            QwenCacheCompat& self;
            ~Reset() { self.capture_.reset(); self.chunks_.clear(); }
        } reset{*this};
        try {
            capture_ = std::make_shared<QwenSnapshot>();
            return capture_->describe(image, chunks_) && uce_.park(persist_live);
        } catch (const std::exception&) { return false; }
    }

    Match best(const std::vector<int64_t>& prompt, const Images& images, bool cvec, uint64_t loop, int64_t floor) {
        Match m;
        if (!enabled()) return m;
        try {
            m.selection = uce_.select({prompt, images, cvec, loop, floor});
            if (!m.selection) return {};
            m.tokens = m.selection.matched();
            const auto& s = m.selection.state()->keys;
            m.live = core::conversation_prefix(s.live, prompt, images) == m.tokens;
            if (!m.live) {
                for (const auto& c : s.checkpoints) {
                    if (c.pinned && c.ids.size() <= size_t(m.tokens)) { m.borrow = false; break; }
                    if (c.ids.size() > size_t(m.tokens)) m.borrow = true;
                }
            }
        } catch (const std::bad_alloc&) { return {}; }
        return m;
    }
    std::optional<Image> take(Match& m) {
        restored_.reset();
        try {
            if (m.selection && admission(m.selection.state()->payload))
                uce_.commit(std::move(m.selection), m.borrow);
        } catch (const std::bad_alloc&) { return {}; }
        return std::exchange(restored_, std::nullopt);
    }

    int64_t longest_tokens() const {
        size_t longest = 0;
        uce_.visit([&](View v) { longest = std::max(longest, v.ids->size()); return true; });
        return longest;
    }
    bool holds(const Tokens& ids, const Images& imgs, bool cvec, uint64_t loop = 0) const {
        bool found = false;
        uce_.visit([&](View v) {
            const auto& s = v.state->keys;
            if (compatible(s, cvec, loop)) {
                found = core::conversation_covers(s.live, ids, imgs);
                for (const auto& c : s.checkpoints) found |= core::conversation_covers(c, ids, imgs);
            }
            return !found;
        });
        return found;
    }
    size_t parked_prefix_tokens(const Tokens& ids, const Images& imgs, const std::vector<Check>& checks,
                                bool cvec, uint64_t loop = 0) const {
        size_t longest = 0;
        uce_.visit([&](View v) {
            const auto& s = v.state->keys;
            if (!compatible(s, cvec, loop)) return true;
            for (const auto& c : s.checkpoints)
                for (const auto& k : checks) if (same(c, k)) longest = std::max(longest, c.ids.size());
            if ((s.live.ids == ids && s.live.imgs == imgs) || core::conversation_prefix(s.live, ids, imgs))
                longest = std::max(longest, s.live.ids.size());
            return true;
        });
        return longest;
    }

    // Scratch belongs to the active generation only and cannot be selected
    // by a request. A rewind limits the extent safe for the next capture.
    size_t retained_bytes() const { return reuse_.bytes(); }
    int64_t retained_tokens() const { return reuse_.unchanged_tokens; }
    void retain(std::vector<core::ConversationKv>&& kv, int64_t n, std::vector<std::vector<core::ConversationKv>>&& stages,
                const Tokens& ids, uint64_t loop = 0) {
        reuse_ = {};
        if (!enabled()) return;
        core::ConversationKvReuse r{std::move(kv), n, n, {}, ids};
#ifdef STRATA_WITH_LOOP
        r.loop_key = loop;
#else
        (void)loop;
#endif
        for (auto& part : stages) r.stages.push_back({std::move(part), n, n, {}, {}});
        if (can_fit(r.bytes(), 0)) reuse_ = std::move(r);
    }
    void limit_reuse(int64_t n) {
        reuse_.unchanged_tokens = std::min(reuse_.unchanged_tokens, n);
        for (auto& s : reuse_.stages) s.unchanged_tokens = reuse_.unchanged_tokens;
        if (reuse_.unchanged_tokens <= 0) reuse_ = {};
    }
    core::ConversationKvReuse take_reuse() { return std::exchange(reuse_, {}); }
    bool has_reuse_for(const Tokens& ids, uint64_t loop = 0) const {
#ifdef STRATA_WITH_LOOP
        if (reuse_.loop_key != loop) return false;
#else
        (void)loop;
#endif
        return !ids.empty() && !reuse_.ids.empty() && ids.front() == reuse_.ids.front();
    }
    core::ConversationKvReuse take_reuse_for(const Tokens& ids, uint64_t loop = 0) {
        size_t n = 0;
        if (has_reuse_for(ids, loop))
            while (n < ids.size() && n < reuse_.ids.size() && ids[n] == reuse_.ids[n]) ++n;
        limit_reuse(n);
        return take_reuse();
    }
};
} // namespace strata::program
