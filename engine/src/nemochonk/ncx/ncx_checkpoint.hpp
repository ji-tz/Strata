#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

struct NcxImgSig {
    uint64_t hash = 0;
    uint64_t bytes = 0;
    int n_tokens = 0;
};

struct NcxCkpt {
    std::vector<int> toks;      // tokens covered by the state (size == pos)
    std::vector<uint8_t> blob;  // per GDP layer: q_conv, k_conv, v_conv, ssm
    std::vector<NcxImgSig> imgs;  // complete images whose [IMG] placeholders lie inside toks
    uint64_t used = 0;
    // MTP drafter state (sp-draft): its K/V cells are positional like the trunk KV (cell j = token j+1 paired with the hidden of j), so a
    // checkpoint only needs the hidden of its last token. mtp_ok == the MTP cells cover exactly [0, toks.size()-1) when it was saved.
    bool mtp_ok = false;
    std::vector<uint16_t> hprev;
};

static size_t ncx_lcp(const std::vector<int>& a, const std::vector<int>& b, size_t lim) {
    size_t n = std::min(std::min(a.size(), b.size()), lim), i = 0;
    while (i < n && a[i] == b[i]) ++i;
    return i;
}

static bool ncx_imgs_prefix_match(const std::vector<NcxImgSig>& c_imgs, const std::vector<uint64_t>& req_h, const std::vector<uint64_t>& req_b) {
    if (c_imgs.size() > req_h.size() || c_imgs.size() > req_b.size()) return false;
    for (size_t i = 0; i < c_imgs.size(); ++i) {
        if (c_imgs[i].hash != req_h[i] || c_imgs[i].bytes != req_b[i]) return false;
    }
    return true;
}

// Live and parked sessions must agree on the last safe image boundary.
static const NcxCkpt* ncx_best_checkpoint(const std::vector<NcxCkpt>& checkpoints,
                                          const std::vector<int>& ids,
                                          const std::vector<uint64_t>& hashes,
                                          const std::vector<uint64_t>& sizes) {
    const NcxCkpt* best = nullptr;
    for (const auto& c : checkpoints) {
        const size_t n = c.toks.size();
        if (n >= ids.size() || (best && n <= best->toks.size())) continue;
        if (ncx_lcp(c.toks, ids, n) == n && ncx_imgs_prefix_match(c.imgs, hashes, sizes))
            best = &c;
    }
    return best;
}
