// CPU-only regression tests for NCX SSD snapshots.
#include "strata/core/unified_session_cache.hpp"
#include <fstream>
#define XXH_INLINE_ALL
#include "../../../third_party/zstd-dec/common/xxhash.h"
#include "ncx_spill.inc"

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d failed: %s\n", __LINE__, #expr); return 1; } } while (0)

int main() {
    namespace fs = std::filesystem;
    strata::core::SpillNamespace ns;
    std::string error;
    const auto root = fs::temp_directory_path() / ("ncx-test-" + std::to_string(std::random_device{}()));
    CHECK(ns.open(root, error));
    NcxSpillLayout layout{32, 2, 4, 3, 8, 2, 16, 123};
    NcxParkedConv p;
    p.saved_len = 16;
    p.prompt_len = 14;
    p.toks.assign(16, 10);
    p.imgs.push_back({91, 128, 16});
    p.dsa_kv.assign(32, 7);
    p.ckpts.emplace_back();
    auto& c = p.ckpts.back();
    c.toks = p.toks;
    c.imgs = p.imgs;
    c.blob.assign(8, 33);
    const auto base = ns.dir() / ("conv-" + std::to_string(ncx_spill_key(p.toks, p.imgs)));
    const auto bin = base.string() + ".bin", meta = base.string() + ".meta";
    for (bool mtp : {false, true}) {
        if (mtp) {
            c.mtp_ok = true;
            c.hprev = {9, 4, 2};
            p.mtp_mpos = 15;
            p.mtp_w = 4;
            p.mtp_ring.assign(16, 5);
        }
        CHECK(ncx_spill_write(ns.dir().string(), p, layout.config));
        uint64_t size = fs::file_size(bin);
        CHECK(size == ncx_spill_size(p));
        CHECK(ncx_spill_meta_write(bin, p, 77, size, layout.config));
        NcxParkedConv stub, restored;
        uint64_t bytes = 0;
        CHECK(ncx_spill_load(meta, stub, layout, 77, bytes, true));
        CHECK(bytes == size && stub.ckpts.front().blob.empty() && stub.toks == p.toks);
        CHECK(ncx_spill_load(bin, restored, layout, 77, bytes, false));
        CHECK(restored.dsa_kv == p.dsa_kv && restored.mtp_ring == p.mtp_ring);
        CHECK(restored.ckpts.front().hprev == c.hprev && restored.ckpts.front().blob == c.blob);
        CHECK(restored.imgs.size() == 1 && ncx_imgs_match_live(p.imgs, restored.imgs));
        // Both directions across the native vector / UCE contiguous boundary.
        NcxParkedConv index;
        std::vector<uint8_t> payload(40);
        CHECK(!ncx_spill_load(bin, index, layout, 77, bytes, false, payload.data(), 39));
        CHECK(ncx_spill_load(bin, index, layout, 77, bytes, false, payload.data(), payload.size()));
        CHECK(index.dsa_kv.empty() && index.ckpts.front().blob.empty());
        CHECK(std::equal(p.dsa_kv.begin(), p.dsa_kv.end(), payload.begin()));
        CHECK(std::equal(c.blob.begin(), c.blob.end(), payload.begin() + 32));
        CHECK(ncx_spill_write(ns.dir().string(), index, layout.config, payload.data(), 32, 8));
        NcxParkedConv legacy;
        CHECK(ncx_spill_load(bin, legacy, layout, 77, bytes, false));
        CHECK(legacy.dsa_kv == p.dsa_kv && legacy.ckpts.front().blob == c.blob);
        CHECK(legacy.mtp_ring == p.mtp_ring && legacy.ckpts.front().hprev == c.hprev);
        auto wrong = layout;
        ++wrong.config;
        CHECK(!ncx_spill_load(bin, restored, wrong, 77, bytes, false));
        CHECK(!ncx_spill_load(meta, stub, layout, 78, bytes, true));
        wrong = layout;
        ++wrong.kv_per_token;
        CHECK(!ncx_spill_load(bin, restored, wrong, 77, bytes, false));
        // Flip a byte in a buffer whose contents are otherwise opaque.
        auto flip = [](const std::string& path, std::streamoff offset) {
            std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
            f.seekg(offset);
            char b = (char)f.get();
            f.seekp(offset);
            f.put((char)(b ^ 1));
            return bool(f.flush());
        };
        const auto pos = size - 8 - (mtp ? 1 : 9);
        CHECK(flip(bin, pos));
        CHECK(!ncx_spill_load(bin, restored, layout, 77, bytes, false));
        CHECK(flip(bin, pos));
        CHECK(ncx_spill_load(bin, restored, layout, 77, bytes, false));
        CHECK(flip(meta, 36));  // payload size, structurally valid after a bit flip
        uint64_t ignored = 0;
        CHECK(!ncx_spill_load(meta, stub, layout, 77, ignored, true));
        fs::resize_file(bin, --bytes);
        CHECK(!ncx_spill_load(bin, restored, layout, 77, bytes, false));
        fs::resize_file(meta, 13);
        CHECK(!ncx_spill_load(meta, stub, layout, 77, bytes, true));
        fs::remove(bin);
        fs::remove(meta);
    }
    {
        constexpr size_t meta = sizeof(NcxParkedConv) + 512;
        constexpr size_t payload = 4096;
        strata::core::UnifiedCache<NcxParkedConv> cache(2 * meta + payload);
        CHECK(cache.enable_disk(root, 4 * payload, error));
        auto save = [&](uint64_t key) {
            return cache.put(key, meta, payload, [&](NcxParkedConv& index, uint8_t* dst) {
                std::fill_n(dst, payload - 16, uint8_t(77));
                NcxCkpt ck;
                for (int i = 0; i < 2; ++i) {
                    ck.blob.assign(8, uint8_t(key + i));
                    if (!ncx_append_checkpoint(index, ck, dst + payload - 16, 2, 8)) return false;
                }
                return !ncx_append_checkpoint(index, ck, dst + payload - 16, 2, 8);
            });
        };
        CHECK(save(1) && save(2));
        CHECK(cache.size() == 2 && cache.disk_bytes() == 2 * payload);
        auto hit = cache.get(1);
        CHECK(hit && hit.index->ckpts[0].blob.empty());
        CHECK(hit.data[0] == 77 && hit.data[payload - 16] == 1 && hit.data[payload - 1] == 2);
        CHECK(!save(3) && cache.size() == 2);
        hit = {};
        CHECK(cache.get(2));
    }
    {
        // One RAM slot, enough bytes for both entries. A swap temporarily
        // pins the incoming peer, then demotes it without deleting its file.
        using Store = strata::core::UnifiedCache<int>;
        Store cache(4096);
        cache.configure(1, 64, [](const int&) { return Store::Backing{}; });
        int reads = 0;
        Store::Backing peer;
        peer.read = [&](uint8_t* dst) {
            ++reads;
            std::fill_n(dst, 16, uint8_t(42));
            return true;
        };
        CHECK(cache.adopt(1, sizeof(int), 16, 7, peer));
        CHECK(reads == 0 && cache.disk_bytes() == 0);
        auto incoming = cache.get(1);
        CHECK(incoming && incoming.data[0] == 42 && reads == 1);
        CHECK(cache.put(2, sizeof(int), 16, [](int& id, uint8_t* dst) {
            id = 8;
            std::fill_n(dst, 16, uint8_t(43));
            return true;
        }));
        cache.finish_swap(1);
        CHECK(incoming.data[0] == 42);
        incoming = {};
        CHECK(cache.resident() == 2 * sizeof(int) + 16);
        CHECK(cache.get(1) && reads == 2);
    }
    {
        using Sessions = strata::core::UnifiedSessionCache<uint64_t, uint64_t>;
        using View = Sessions::View;
        Sessions::Tokens ids(32, 10);
        uint64_t image = 1, restored = 0;
        int captures = 0;
        Sessions::Callbacks cb;
        cb.live = [&] { return View{&ids, image}; };
        cb.same = [](View a, View b) { return a.state == b.state; };
        cb.match = [](View v, uint64_t requested) { return v.state == requested ? 16u : 0u; };
        cb.measure = [](View) { return 32; };
        cb.capture = [&](View v, uint8_t* dst) {
            ++captures;
            std::fill_n(dst, 32, uint8_t(v.state));
            return true;
        };
        cb.restore = [&](View v, const uint8_t* src) {
            if (v.matched == 16 && src[0] == v.state) restored = v.state;
        };
        {
            Sessions idle(4096, 16, cb);
            auto codec = [](View) {
                return Sessions::Backing{32, [](const uint8_t* src) { return src[0] == 1; },
                    [](uint8_t* dst) { dst[0] = 1; return true; }, [] { return true; }};
            };
            auto fits = [](size_t) { return true; };
            idle.configure(1, 512, false, codec, fits);
            CHECK(!idle.park(true) && !captures);
            idle.configure(1, 512, true, codec, fits);
            CHECK(idle.park(true) && captures == 1);
            image = 2;
            idle.saw_prompt(1000000, 1.0);
            CHECK(!idle.park(true) && captures == 1);
            CHECK(idle.park() && captures == 2); // ordinary swaps still park
            CHECK(idle.resume(1) && restored == 1);
            captures = 0;
            restored = 0;
            image = 1;
        }
        Sessions sessions(4096, 16, std::move(cb));
        CHECK(sessions.park());
        image = 2;
        CHECK(sessions.park()); // same placeholder tokens, different image
        image = 3;
        {
            auto pending = sessions.select(1);
            CHECK(pending && pending.matched() == 16 && pending.state() == 1);
            // Simulate an image validation failure before committing the swap.
        }
        CHECK(!restored && captures == 2);
        CHECK(sessions.resume(1) && restored == 1 && captures == 3);
        CHECK(sessions.resume(2) && restored == 2 && captures == 3);
    }
    {
        using Store = strata::core::UnifiedCache<int>;
        bool fits = true, write_ok = true;
        int captures = 0, reads = 0;
        auto capture = [&](int& id, uint8_t* data) {
            ++captures;
            id = 42;
            data[0] = 42;
            return true;
        };
        auto codec = [&](const int&) {
            return Store::Backing{128, [&](const uint8_t* src) { return write_ok && src[0] == 42; },
                [&](uint8_t* dst) { ++reads; dst[0] = 42; return true; }, [] { return true; }};
        };
        auto temporary = [&](size_t n) { return fits && n <= 128 + sizeof(int); };
        Store cache(64);
        cache.configure(1, 512, codec);
        CHECK(!cache.put(1, sizeof(int), 128, capture) && !captures);
        cache.configure(1, 512, codec, temporary);
        CHECK(cache.put(1, sizeof(int), 128, capture));
        CHECK(cache.resident() == sizeof(int) && cache.disk_bytes() == 128);
        fits = false;
        CHECK(!cache.get(1) && !reads);
        CHECK(!cache.put(2, sizeof(int), 128, capture) && captures == 1);
        fits = true;
        CHECK(cache.get(1).data[0] == 42 && cache.get(1).data[0] == 42 && reads == 2);
        write_ok = false;
        CHECK(!cache.put(2, sizeof(int), 128, capture));
        CHECK(cache.size() == 1 && cache.disk_bytes() == 128 && cache.resident() == sizeof(int));
        Store restart(64);
        restart.configure(1, 512, codec, temporary);
        CHECK(restart.adopt(1, sizeof(int), 128, 42, codec(42)));
        CHECK(restart.get(1) && restart.resident() == sizeof(int));
        Store low(512, [](size_t) { return false; });
        low.configure(1, 512, codec, temporary);
        write_ok = true;
        CHECK(low.put(1, sizeof(int), 128, capture));
        CHECK(low.get(1) && low.resident() == sizeof(int));
    }
    ns.close();
    fs::remove(root);
    std::puts("ncx_spill_test passed");
}
