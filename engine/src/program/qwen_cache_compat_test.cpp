#include "strata/program/qwen_cache_compat.hpp"
#include <random>
#include <source_location>
#include <stdexcept>

using namespace strata::core;
using strata::program::QwenCacheCompat;

static void check(bool ok, std::source_location loc = std::source_location::current()) {
    if (!ok) throw std::runtime_error("Qwen UCE check failed at line " + std::to_string(loc.line()));
}

static SavedConversation snapshot(int id = 1) {
    SavedConversation s;
    s.layer_hi = 2;
    s.live.ids = {id, 2, 3, 4};
    s.live.imgs = {{0, 123}};
    s.live.gdn = {42, 24};
    s.live.block_pos = {42};
    s.live.dev_tag = 77;
    s.checkpoints.push_back(s.live);
    s.checkpoints[0].ids.resize(2);
    s.checkpoints[0].plan = {2, 0, 6, 16, 0.25, false, true};
    s.checkpoints.push_back(s.live);
    s.checkpoints[1].ids.resize(3);
    auto& layer = s.kv.emplace_back();
    layer.k = {5, 6};
    layer.v = {10};
    layer.k_scale = {7};
    layer.v_scale = {8};
    layer.pooled = {9};
    layer.dev_tag = 123;
    return s;
}

int main() {
    const std::vector<int64_t> prompt{1, 2, 3, 4, 5};
    const std::vector<ConversationImageKey> images{{0, 123}};
    QwenCacheCompat cache(1 << 20, 1);
    check(!QwenCacheCompat(1, 1).put(snapshot()));
    check(!QwenCacheCompat(1 << 20, 0).put(snapshot()));
    check(!QwenCacheCompat(1 << 20, 1, 5).put(snapshot()));
    check(cache.put(snapshot()));
    check(!cache.put(snapshot()));
    check(!cache.best(prompt, images, false, 0, 0).tokens);
    check(!cache.best(prompt, {{0, 456}}, true, 0, 0).tokens);
    check(!cache.best(prompt, images, true, 0, 4).tokens);
    check(!cache.best(prompt, images, true, 7, 0).tokens);
    check(cache.best({1, 2, 3, 4}, images, true, 0, 0).tokens == 3);
    auto branch = cache.best({1, 2, 9}, images, true, 0, 0);
    check(branch.borrow && !branch.live && branch.tokens == 2);
    check(cache.take(branch).has_value() && cache.size() == 1);
    auto hit = cache.best(prompt, images, true, 0, 0);
    check(hit.live && hit.tokens == 4);
    auto out = cache.take(hit);
    check(out && out->live.gdn == snapshot().live.gdn && out->live.dev_tag == 0);
    check(!out->kv[0].dev_tag && out->kv[0].k == ConversationBuffer{5, 6});
    check(out->kv[0].v_scale == ConversationBuffer{8} && out->kv[0].pooled == ConversationBuffer{9});
    check(!cache.take(hit) && !cache.size());
    check(cache.put(snapshot()) && cache.put(snapshot(8)) && cache.evictions() == 1);
    check(!cache.best(prompt, images, true, 0, 0).tokens);
    check(cache.clear() == 1 && cache.bytes() == 0);

    auto multi = snapshot();
    multi.live.gdn.clear();
    multi.stage_images.push_back(snapshot());
    auto& second = multi.stage_images[0];
    second.layer_lo = 2;
    second.layer_hi = 5;
    second.kv[0].k = {77};
    second.checkpoints[0].gdn = {9, 8};
    second.live.ids[0] = 99;
    check(!cache.put(multi));
    second.live.ids[0] = 1;
    auto shared = std::make_shared<CheckpointSharedPayload>();
    shared->gdn = {101};
    multi.checkpoints[1].shared_payload = shared;
    namespace fs = std::filesystem;
    const auto root = fs::temp_directory_path() / ("strata-qwen-test-" + std::to_string(std::random_device{}()));
    check(fs::create_directory(root));
    constexpr uint64_t fp = 123456;
    {
        QwenCacheCompat owner(1 << 20, 1);
        check(owner.open(root, fp, 16, 0, true));
        check(owner.put(multi) && owner.put(snapshot(8)));
        owner.flush();
        check(owner.disk_bytes() > 0 && owner.size() == 2);
        // One RAM slot forces the first image through UCE's SSD read callback.
        auto m = owner.best(prompt, images, true, 0, 0);
        auto restored = owner.take(m);
        check(restored && restored->stage_images.size() == 1);
        const auto& part = restored->stage_images.front();
        check(part.layer_lo == 2 && part.layer_hi == 5 && part.live.gdn == second.live.gdn);
        check(part.checkpoints[0].gdn == second.checkpoints[0].gdn && part.kv[0].k == second.kv[0].k);
        check(restored->checkpoints[1].gdn == shared->gdn);
        const auto& plan = restored->checkpoints[0].plan;
        check(plan.chunk == 2 && plan.to == 6 && plan.pipe == 0.25 && plan.chunked);
        QwenCacheCompat peer(1 << 20, 1);
        check(peer.open(root / "reader", fp, 16, 0, true, {root.string()}));
        auto remote = peer.best(prompt, images, true, 0, 0);
        check(peer.take(remote).has_value() && peer.disk_bytes() == 0);
        peer.clear();
    }
    {
        QwenCacheCompat wrong(1 << 20, 1);
        check(wrong.open(root, fp + 1, 16, 0, true) && !wrong.size());
        QwenCacheCompat restarted(1 << 20, 1);
        check(restarted.open(root, fp, 16, 0, true) && restarted.size() == 2);
        auto m = restarted.best(prompt, images, true, 0, 0);
        auto restored = restarted.take(m);
        check(restored && restored->live.ids == multi.live.ids);
    }
    for (const auto& f : fs::recursive_directory_iterator(root)) {
        if (f.path().extension() != ".uce") continue;
        std::fstream file(f.path(), std::ios::binary | std::ios::in | std::ios::out);
        file.seekp(-1, std::ios::end);
        file.put(char(123));
    }
    {
        QwenCacheCompat corrupt(1 << 20, 1);
        check(corrupt.open(root, fp, 16, 0, true));
        check(!corrupt.best(prompt, images, true, 0, 0).tokens);
        corrupt.clear();
        check(!corrupt.size() && !corrupt.disk_bytes());
    }
    {
        // The descriptor fits but the payload cannot occupy a RAM slot.
        QwenCacheCompat small(8192, 1);
        check(small.open(root, fp + 2, 16, 0, true));
        auto large = snapshot();
        large.kv[0].k.resize(32768);
        check(small.put(large) && small.bytes() <= 8192 && small.disk_bytes() > 32768);
        auto m = small.best(prompt, images, true, 0, 0);
        auto tmp = small.take(m);
        check(tmp && tmp->kv[0].k == large.kv[0].k && small.bytes() <= 8192);
        check(small.clear() == 1 && !small.disk_bytes());
        check(small.put(snapshot(), true));
        check(small.disk_bytes() > 0 && small.clear() == 1);
    }
    {
        QwenCacheCompat ram(1 << 20, 2);
        auto s = snapshot();
        s.checkpoints.front().pinned = true;
        check(ram.put(s) && !ram.evict_oldest());
        check(ram.put(snapshot(2)) && ram.evict_oldest() && ram.size() == 1);
        check(ram.holds(s.live.ids, images, true));
        ram.retain(std::move(s.kv), 4, {}, s.live.ids);
        ram.limit_reuse(3);
        check(ram.take_reuse_for({1, 2, 8}).unchanged_tokens == 2);
        check(!ram.retained_bytes());
    }
    fs::remove_all(root);
}
