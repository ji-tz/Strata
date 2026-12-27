// NCX compatibility boundary. The serve loop borrows a checkpoint until
// commit. UCE owns the session index, admission, swap and disk worker.
static size_t ncx_dsa_kv_layer_bytes(const Engine& e, int len) {
    const size_t kv_rb = nc_kv_row_bytes(ATT_HD, e.kv_type);
    return (size_t)len * (2 * kv_rb + (size_t)IDX_HD * 2);
}

static size_t ncx_mtp_ring_bytes(const Engine& e) {
    if (!e.mtp.loaded || !e.mtp.kc_i8 || e.mtp.W_mtp <= 0) return 0;
    return (size_t)e.mtp.W_mtp * ((size_t)ATT_HD * 2 + 8);
}

static size_t ncx_park_need_bytes(const Engine& e, int len, const std::vector<int>& live, const std::vector<NcxImgSig>& live_imgs,
                                  const std::vector<NcxCkpt>& cks, size_t* count = nullptr) {
    size_t n_dsa = 0;
    for (const auto& l : e.L) if (l.mixer == 2) ++n_dsa;
    size_t bytes = n_dsa * ncx_dsa_kv_layer_bytes(e, len) + (size_t)len * sizeof(int);
    bool has_end = false;
    bool need_mtp = false;
    for (const auto& c : cks) {
        if (c.toks.size() < 16 || c.toks.size() > (size_t)len) continue;
        if (ncx_lcp(c.toks, live, c.toks.size()) < c.toks.size() || !ncx_imgs_match_live(c.imgs, live_imgs)) continue;
        if (count) ++*count;
        bytes += c.blob.size() + c.hprev.size() * 2 + c.toks.size() * sizeof(int);
        if (c.toks.size() == (size_t)len) has_end = true;
        if (c.mtp_ok) need_mtp = true;
    }
    const bool mtp_valid = e.mtp.loaded && e.mtp.mpos == len - 1 && len > 1;
    if (!has_end) {
        if (count) ++*count;
        bytes += ncx_ckpt_layer_bytes() * 32 + (size_t)len * sizeof(int);
        if (mtp_valid) { need_mtp = true; bytes += (size_t)H * 2; }
    }
    if (mtp_valid && need_mtp) bytes += ncx_mtp_ring_bytes(e);
    return bytes;
}

static bool ncx_park_save(Engine& e, NcxParkedConv& p, const std::vector<int>& live, const std::vector<NcxImgSig>& live_imgs,
                          const std::vector<NcxCkpt>& cks, uint8_t* kv, uint8_t* gdp,
                          size_t count, size_t stride) {
    const int len = e.pos;
    p.saved_len = len;
    p.toks.assign(live.begin(), live.begin() + len);
    p.ckpts.clear();
    bool has_end = false;
    for (const auto& c : cks) {
        if (c.toks.size() < 16 || c.toks.size() > (size_t)len) continue;
        if (ncx_lcp(c.toks, p.toks, c.toks.size()) < c.toks.size() || !ncx_imgs_match_live(c.imgs, live_imgs)) continue;
        if (!ncx_append_checkpoint(p, c, gdp, count, stride)) return false;
        if (c.toks.size() == (size_t)len) has_end = true;
    }
    if (!has_end) {
        NcxCkpt end_c;
        end_c.toks = p.toks;
        end_c.imgs = live_imgs;
        ncx_ckpt_save(e, end_c);
        if (!ncx_append_checkpoint(p, end_c, gdp, count, stride)) return false;
    }
    const size_t kv_rb = nc_kv_row_bytes(ATT_HD, e.kv_type);
    const size_t kc_b = (size_t)len * kv_rb;
    const size_t vc_b = kc_b;
    const size_t ikc_b = (size_t)len * IDX_HD * 2;
    const size_t lb = kc_b + vc_b + ikc_b;
    size_t off = 0;
    for (const auto& l : e.L) {
        if (l.mixer != 2) continue;
        uint8_t* b = kv + off;
        CK(cudaMemcpyAsync(b, l.dsa.kc, kc_b, cudaMemcpyDeviceToHost, e.st));
        CK(cudaMemcpyAsync(b + kc_b, l.dsa.vc, vc_b, cudaMemcpyDeviceToHost, e.st));
        CK(cudaMemcpyAsync(b + kc_b + vc_b, l.dsa.ikc, ikc_b, cudaMemcpyDeviceToHost, e.st));
        off += lb;
    }
    const bool mtp_valid = e.mtp.loaded && e.mtp.mpos == len - 1 && len > 1 && e.mtp.kc_i8 != nullptr;
    bool any_mtp = false;
    if (mtp_valid) {
        for (const auto& c : p.ckpts) if (c.mtp_ok) { any_mtp = true; break; }
    } else {
        for (auto& c : p.ckpts) { c.mtp_ok = false; c.hprev.clear(); }
    }
    if (mtp_valid && any_mtp) {
        p.mtp_mpos = e.mtp.mpos;
        p.mtp_mpos_lo = e.mtp.mpos_lo;
        p.mtp_ring_max = e.mtp.ring_max_written;
        p.mtp_w = e.mtp.W_mtp;
        const size_t kb = (size_t)p.mtp_w * ATT_HD;
        const size_t sb = (size_t)p.mtp_w * sizeof(float);
        p.mtp_ring.resize(2 * kb + 2 * sb);
        CK(cudaMemcpyAsync(p.mtp_ring.data(), e.mtp.kc_i8, kb, cudaMemcpyDeviceToHost, e.st));
        CK(cudaMemcpyAsync(p.mtp_ring.data() + kb, e.mtp.vc_i8, kb, cudaMemcpyDeviceToHost, e.st));
        CK(cudaMemcpyAsync(p.mtp_ring.data() + 2 * kb, e.mtp.ks_f32, sb, cudaMemcpyDeviceToHost, e.st));
        CK(cudaMemcpyAsync(p.mtp_ring.data() + 2 * kb + sb, e.mtp.vs_f32, sb, cudaMemcpyDeviceToHost, e.st));
    } else {
        p.mtp_ring.clear();
        p.mtp_w = 0;
    }
    CK(cudaStreamSynchronize(e.st));
    return p.ckpts.size() == count;
}

static bool ncx_park_restore(Engine& e, const NcxParkedConv& p, const NcxCkpt& ck, size_t& h2d_bytes_out, const uint8_t* kv, size_t stride) {
    const int pc = (int)ck.toks.size();
    e.reset();
    e.mtp.reset_ring(0);
    if (e.kv_elastic) {
        if (!e.ensure_kv_for(pc)) {
            std::fprintf(stderr, "[ncx] elastic KV: out of memory restoring %d tokens\n", pc);
            return false;
        }
    }
    e.kv_ensure(pc);
    const size_t kv_rb = nc_kv_row_bytes(ATT_HD, e.kv_type);
    const size_t saved_kc_b = (size_t)p.saved_len * kv_rb;
    const size_t saved_vc_b = saved_kc_b;
    const size_t saved_ikc_b = (size_t)p.saved_len * IDX_HD * 2;
    const size_t saved_lb = saved_kc_b + saved_vc_b + saved_ikc_b;
    const size_t copy_kc_b = (size_t)pc * kv_rb;
    const size_t copy_vc_b = copy_kc_b;
    const size_t copy_ikc_b = (size_t)pc * IDX_HD * 2;
    size_t h2d_bytes = 0;
    size_t off = 0;
    for (auto& l : e.L) {
        if (l.mixer != 2) continue;
        const uint8_t* b = kv + off;
        CK(cudaMemcpyAsync(l.dsa.kc, b, copy_kc_b, cudaMemcpyHostToDevice, e.st));
        CK(cudaMemcpyAsync(l.dsa.vc, b + saved_kc_b, copy_vc_b, cudaMemcpyHostToDevice, e.st));
        CK(cudaMemcpyAsync(l.dsa.ikc, b + saved_kc_b + saved_vc_b, copy_ikc_b, cudaMemcpyHostToDevice, e.st));
        h2d_bytes += copy_kc_b + copy_vc_b + copy_ikc_b;
        off += saved_lb;
    }
    if (e.mtp.loaded && ck.mtp_ok && p.mtp_w == e.mtp.W_mtp && !p.mtp_ring.empty()) {
        const size_t kb = (size_t)p.mtp_w * ATT_HD;
        const size_t sb = (size_t)p.mtp_w * sizeof(float);
        CK(cudaMemcpyAsync(e.mtp.kc_i8, p.mtp_ring.data(), kb, cudaMemcpyHostToDevice, e.st));
        CK(cudaMemcpyAsync(e.mtp.vc_i8, p.mtp_ring.data() + kb, kb, cudaMemcpyHostToDevice, e.st));
        CK(cudaMemcpyAsync(e.mtp.ks_f32, p.mtp_ring.data() + 2 * kb, sb, cudaMemcpyHostToDevice, e.st));
        CK(cudaMemcpyAsync(e.mtp.vs_f32, p.mtp_ring.data() + 2 * kb + sb, sb, cudaMemcpyHostToDevice, e.st));
        e.mtp.mpos_lo = p.mtp_mpos_lo;
        e.mtp.ring_max_written = p.mtp_ring_max;
        h2d_bytes += p.mtp_ring.size();
    }
    const auto* gdp = kv + off + (&ck - p.ckpts.data()) * stride;
    ncx_ckpt_restore(e, ck, gdp);
    h2d_bytes += stride + (ck.mtp_ok ? ck.hprev.size() * 2 : 0);
    h2d_bytes_out = h2d_bytes;
    return true;
}


class NcxConversationCache {
    struct Request {
        const std::vector<int>& ids;
        const std::vector<uint64_t>& hashes;
        const std::vector<uint64_t>& bytes;
    };
    struct Session : NcxParkedConv {
        size_t count = 0;
        size_t metadata = 0;
    };
    using Uce = strata::core::UnifiedSessionCache<std::shared_ptr<Session>, Request>;
    using View = Uce::View;

    Engine& e;
    std::vector<NcxCkpt>& cks;
    std::vector<int>& live;
    std::vector<NcxImgSig>& live_imgs;
    uint64_t& clock;
    int& prompt_len;
    int max_ckpts;
    bool prefix_cache;
    NcxSpillLayout layout{};
    uint64_t spill_fp = 0;
    strata::core::SpillNamespace space;
    std::string peer;
    std::vector<int> live_ids;
    bool restore_ok = true;
    std::unique_ptr<Uce> uce;
    Uce::Selection selection;

    static const NcxCkpt* checkpoint(const std::vector<NcxCkpt>& list, size_t length) {
        for (const auto& c : list) if (c.toks.size() == length) return &c;
        return nullptr;
    }
    void install_checkpoints(const NcxParkedConv& snapshot, const NcxCkpt& chosen, const uint8_t* data) {
        cks.clear();
        for (const auto& c : snapshot.ckpts) {
            if (c.toks.size() > chosen.toks.size() || !ncx_imgs_match_live(c.imgs, chosen.imgs) ||
                ncx_lcp(c.toks, chosen.toks, c.toks.size()) != c.toks.size()) continue;
            NcxCkpt copy = c;
            if (data) {
                const auto* blob = data + layout.kv_per_token * snapshot.saved_len +
                                   (&c - snapshot.ckpts.data()) * layout.blob;
                copy.blob.assign(blob, blob + layout.blob);
            }
            copy.used = ++clock;
            cks.push_back(std::move(copy));
        }
        while ((int)cks.size() > max_ckpts) {
            auto shortest = std::min_element(cks.begin(), cks.end(), [](const auto& a, const auto& b) {
                return a.toks.size() < b.toks.size();
            });
            cks.erase(shortest);
        }
    }
    // The same NCSPILL2 codec serves new captures, restarts and read-only peers.
    // Worker callbacks own their inputs and never access the engine.
    Uce::Backing backing(std::shared_ptr<Session> state, std::filesystem::path path,
                         uint64_t existing, bool readonly) const {
        const size_t kv = layout.kv_per_token * state->saved_len;
        const size_t payload = kv + layout.blob * state->ckpts.size();
        const uint64_t bytes = existing ? existing : ncx_spill_size(*state) + payload;
        const auto format = layout;
        const auto fp = spill_fp;
        Uce::Backing b;
        b.bytes = readonly ? 0 : bytes;
        b.read = [state, path, format, fp, bytes, payload](uint8_t* dst) {
            NcxParkedConv p;
            uint64_t size = bytes;
            if (!ncx_spill_load(path.string(), p, format, fp, size, false, dst, payload) ||
                p.toks != state->toks || p.ckpts.size() != state->ckpts.size() ||
                p.imgs.size() != state->imgs.size() || !ncx_imgs_match_live(p.imgs, state->imgs)) return false;
            for (size_t i = 0; i < p.ckpts.size(); ++i) {
                const auto& a = p.ckpts[i];
                const auto& c = state->ckpts[i];
                if (a.toks != c.toks || a.imgs.size() != c.imgs.size() || !ncx_imgs_match_live(a.imgs, c.imgs))
                    return false;
            }
            static_cast<NcxParkedConv&>(*state) = std::move(p);
            return true;
        };
        if (!readonly) {
            b.write = [state, path, format, fp, kv, bytes](const uint8_t* data) {
                return ncx_spill_write(path.parent_path().string(), *state, format.config, data, kv, format.blob) &&
                       std::filesystem::file_size(path) == bytes &&
                       ncx_spill_meta_write(path.string(), *state, fp, bytes, format.config);
            };
            b.remove = [path] {
                std::error_code ec;
                auto meta = path;
                std::filesystem::remove(meta.replace_extension(".meta"), ec);
                std::filesystem::remove(path, ec);
                return !ec;
            };
        }
        return b;
    }

    uint64_t scan(const std::filesystem::path& dir, bool readonly, bool count_only) {
        uint64_t retained = 0;
        std::error_code ec;
        for (std::filesystem::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
            const auto& meta = it->path();
            std::error_code err;
            if (meta.extension() != ".meta" || it->is_symlink(err) || !it->is_regular_file(err)) continue;
            auto bin = meta;
            bin.replace_extension(".bin");
            if (std::filesystem::is_symlink(bin, err) || !std::filesystem::is_regular_file(bin, err)) continue;
            auto p = std::make_shared<Session>();
            uint64_t bytes = 0;
            if (!ncx_spill_load(meta.string(), *p, layout, spill_fp, bytes, true) ||
                !bytes || std::filesystem::file_size(bin, err) != bytes || err) continue;
            if (bin.filename() != "conv-" + std::to_string(ncx_spill_key(p->toks, p->imgs)) + ".bin") continue;
            retained += bytes;
            if (count_only) continue;
            const size_t payload = layout.kv_per_token * p->saved_len + layout.blob * p->ckpts.size();
            if (bytes < payload) continue;
            p->metadata = sizeof(Session) + bytes - payload + p->ckpts.size() * sizeof(NcxCkpt);
            uce->adopt({&p->toks, p}, payload, backing(p, bin, bytes, readonly));
        }
        return retained;
    }

public:
    bool imgs_at_pos(size_t pos_lim, std::vector<NcxImgSig>& out_imgs) const {
        out_imgs.clear();
        size_t n10 = 0;
        for (size_t i = 0; i < pos_lim; ++i) n10 += (live[i] == 10);
        if (n10 == 0) return true;
        size_t acc = 0;
        for (const auto& im : live_imgs) {
            if (acc >= n10) break;
            acc += (size_t)im.n_tokens;
            out_imgs.push_back(im);
        }
        return acc == n10;
    }

    NcxConversationCache(Engine& engine, std::vector<NcxCkpt>& checkpoints, std::vector<int>& ids,
                         std::vector<NcxImgSig>& images, uint64_t& tick, int& prompt, int tmax,
                         bool prefix, int limit, NcxVision* vis, int conv_cache_mib, int conv_cache_slots,
                         int conv_min_tokens, std::string conv_spill_dir, int conv_spill_mib,
                         const std::string& peer_dir, bool persist, int floor_mib,
                         const std::string& dmtp_path, const std::string& vision_path)
        : e(engine), cks(checkpoints), live(ids), live_imgs(images), clock(tick), prompt_len(prompt),
          max_ckpts(limit), prefix_cache(prefix) {
        if (!prefix_cache || conv_cache_mib <= 0) return;
        const auto model_dir = std::filesystem::path(e.pack.path).parent_path();
        if (conv_spill_dir.empty() && model_dir.parent_path().filename() == "packs")
            conv_spill_dir = (model_dir.parent_path().parent_path() / "conversation-spill").string();
        bool spill_on = !conv_spill_dir.empty() && conv_spill_mib != 0;
        spill_fp = 14695981039346656037ull;
        for (char c : e.pack.path) { spill_fp ^= (uint64_t)(unsigned char)c; spill_fp *= 1099511628211ull; }
        spill_fp ^= e.pack.size + (uint64_t)VOCAB * 31ull + (uint64_t)e.max_ctx;
        uint64_t cfg_fp = 14695981039346656037ull;
        {
            std::string cfg = "NCX2|" + std::to_string(tmax) + "|" + std::to_string(e.max_ctx) + "|" + std::to_string(prefix_cache ? 1 : 0) + "|" +
                std::to_string(max_ckpts) + "|" + std::to_string(conv_cache_mib) + "|" + std::to_string(conv_cache_slots) + "|" +
                std::to_string(conv_min_tokens) + "|" + std::to_string(e.mtp.loaded ? 1 : 0) + "|" + std::to_string(vis ? 1 : 0);
            cfg += "|" + std::to_string((int)e.kv_type) + "|" + std::to_string(e.mtp.W_mtp);
            for (const std::string& file : {e.pack.path, dmtp_path, vision_path}) {
                if (file.empty()) continue;
                std::error_code ec;
                const auto stamp = std::filesystem::last_write_time(file, ec);
                if (!ec) cfg += "|" + file + "|" + std::to_string(stamp.time_since_epoch().count());
            }
            for (char c : cfg) { cfg_fp ^= (uint64_t)(unsigned char)c; cfg_fp *= 1099511628211ull; }
        }
        layout = {e.max_ctx, max_ckpts, e.mtp.W_mtp, H, 0, 0, ncx_mtp_ring_bytes(e), cfg_fp};
        for (const auto& l : e.L) {
            if (l.mixer == 1) layout.blob += ncx_ckpt_layer_bytes();
            if (l.mixer == 2) layout.kv_per_token += ncx_dsa_kv_layer_bytes(e, 1);
        }
        spill_fp ^= cfg_fp;
        Uce::Callbacks cb;
        cb.live = [this]() -> View {
            if (e.pos <= 0 || live.size() < size_t(e.pos)) return {};
            auto state = std::make_shared<Session>();
            if (!imgs_at_pos(e.pos, state->imgs)) return {};
            live_ids.assign(live.begin(), live.begin() + e.pos);
            return {&live_ids, std::move(state)};
        };
        cb.same = [](View a, View b) {
            return a.state->imgs.size() == b.state->imgs.size() &&
                   ncx_imgs_match_live(a.state->imgs, b.state->imgs);
        };
        cb.match = [this](View v, const Request& req) {
            size_t longest = 0;
            for (const auto& c : v.state->saved_len ? v.state->ckpts : cks) {
                const size_t n = c.toks.size();
                if (n <= longest || n >= req.ids.size() || n > v.ids->size()) continue;
                if (ncx_lcp(c.toks, req.ids, n) == n && ncx_imgs_prefix_match(c.imgs, req.hashes, req.bytes))
                    longest = n;
            }
            return longest;
        };
        cb.measure = [this](View v) -> size_t {
            auto& p = *v.state;
            const auto estimate = ncx_park_need_bytes(e, e.pos, live, p.imgs, cks, &p.count);
            const auto payload = v.ids->size() * layout.kv_per_token + p.count * layout.blob;
            if (estimate < payload) return 0;
            const auto images = p.imgs.size() * sizeof(NcxImgSig);
            p.metadata = sizeof(Session) + estimate - payload + images +
                         (cks.size() + 1) * (sizeof(NcxCkpt) + images);
            return payload;
        };
        cb.metadata = [](View v) { return v.state->metadata; };
        cb.capture = [this](View v, uint8_t* dst) {
            auto& p = *v.state;
            p.ckpts.reserve(cks.size() + 1);
            auto* gdp = dst + v.ids->size() * layout.kv_per_token;
            if (!ncx_park_save(e, p, live, p.imgs, cks, dst, gdp, p.count, layout.blob)) return false;
            p.prompt_len = prompt_len > 0 && prompt_len <= p.saved_len ? prompt_len : p.saved_len;
            return true;
        };
        cb.restore = [this](View v, const uint8_t* data) {
            const auto* c = checkpoint(v.state->ckpts, v.matched);
            size_t bytes = 0;
            restore_ok = c && ncx_park_restore(e, *v.state, *c, bytes, data, layout.blob);
            if (restore_ok) install_checkpoints(*v.state, *c, data);
        };
        const size_t reserve = size_t((e.arch.integrated ? 4096 : 2048) +
                                      (e.vision_loaded_cpu ? 2048 : 0)) << 20;
        auto fits = [](size_t need, size_t floor) {
            const double available = ncx_host_avail_bytes();
            return available >= double(need) + double(floor);
        };
        uce = std::make_unique<Uce>(size_t(conv_cache_mib) << 20, conv_min_tokens, std::move(cb),
                                    [=](size_t need) { return fits(need, reserve); });
        size_t disk = 0;
        if (spill_on) {
            std::error_code ec;
            std::string why;
            std::filesystem::create_directories(conv_spill_dir, ec);
            const auto available = std::filesystem::space(conv_spill_dir, ec).available;
            if (!ec && space.open(conv_spill_dir, why, nullptr, persist ? &spill_fp : nullptr)) {
                const auto retained = space.persistent() ? scan(space.dir(), false, true) : 0;
                disk = strata::core::spill_start_cap(available + retained, conv_spill_mib, uint64_t(floor_mib) << 20);
            }
            if (disk < strata::core::kSpillMinCap) {
                disk = 0;
                space.close();
                std::fprintf(stderr, "[ncx] UCE SSD unavailable: %s\n", why.empty() ? "insufficient space" : why.c_str());
            } else peer = peer_dir;
        }
        uce->configure(conv_cache_slots, disk, space.persistent(), [this](View v) {
            const auto name = "conv-" + std::to_string(ncx_spill_key(*v.ids, v.state->imgs)) + ".bin";
            return backing(v.state, space.dir() / name, 0, false);
        }, [=](size_t need) { return fits(need, size_t(512) << 20); });
        if (space.persistent()) scan(space.dir(), false, false);
        std::fprintf(stderr, "[ncx] UCE session cache enabled, SSD budget=%zu MiB\n", disk >> 20);
    }

    bool persistent() const { return space.persistent(); }
    void saw_prompt(int tokens, double ms) { if (uce) uce->saw_prompt(tokens, ms); }
    void persist_live() { if (persistent()) uce->park(true); }

    const NcxCkpt* select(const std::vector<int>& ids, const std::vector<uint64_t>& hashes,
                          const std::vector<uint64_t>& bytes) {
        if (!prefix_cache) return nullptr;
        if (uce) {
            selection = {};
            if (!peer.empty()) {
                strata::core::SpillNamespace remote;
                std::string why;
                if (remote.open_readonly(peer, why, &spill_fp)) scan(remote.dir(), true, false);
            }
            selection = uce->select({ids, hashes, bytes});
            return checkpoint(selection ? selection.state()->ckpts : cks, selection.matched());
        }
        // Live prefix reuse remains available with a zero conversation budget.
        const NcxCkpt* best = nullptr;
        for (const auto& c : cks) {
            const auto n = c.toks.size();
            if (n < ids.size() && (!best || n > best->toks.size()) &&
                ncx_lcp(c.toks, ids, n) == n && ncx_imgs_prefix_match(c.imgs, hashes, bytes)) best = &c;
        }
        return best;
    }

    bool commit(const NcxCkpt* chosen) {
        const auto length = chosen ? chosen->toks.size() : 0;
        if (uce && uce->commit(std::move(selection))) {
            if (!restore_ok) return false;
            chosen = checkpoint(cks, length);
            if (!chosen) return false;
            live = chosen->toks;
        } else if (chosen) {
            ncx_ckpt_restore(e, *chosen);
            live.resize(length);
            for (auto& c : cks) if (&c == chosen) c.used = ++clock;
        } else {
            e.reset();
            e.mtp.reset_ring(0);
            live.clear();
            prompt_len = 0;
            cks.clear();
        }
        return true;
    }
};
