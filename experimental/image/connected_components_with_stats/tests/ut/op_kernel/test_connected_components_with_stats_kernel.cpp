/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <cmath>
#include <cstring>
#include <tuple>
#include <vector>
#include <gtest/gtest.h>
#include "tikicpulib.h"
#include "../../../op_kernel/connected_components_with_stats.h"

template <uint32_t CONNECTIVITY, uint32_t HEIGHT, bool PAIR_MATRIX = false, bool LINE_ONLY = false>
void CcDebugInvoke(GM_ADDR x, GM_ADDR n, GM_ADDR l, GM_ADDR s, GM_ADDR c, GM_ADDR ws,
                   const ConnectedComponentsWithStatsTilingData& data)
{
    CcStats::Kernel<CONNECTIVITY, HEIGHT, PAIR_MATRIX, LINE_ONLY> op;
    op.Init(x, n, l, s, c, ws, data);
    op.Process();
}
void CcUnderTest(GM_ADDR x, GM_ADDR n, GM_ADDR l, GM_ADDR s, GM_ADDR c, GM_ADDR ws, GM_ADDR t)
{
    const auto& data = *reinterpret_cast<ConnectedComponentsWithStatsTilingData*>(t);
    if ((data.height == 1 || data.width == 1) && data.height * data.width >= 256) {
        CcDebugInvoke<0, 0, false, true>(x, n, l, s, c, ws, data);
    } else if (data.height < 32 || data.width < 32 || data.height * data.width < 262144) {
        if (data.connectivity == 4)
            CcDebugInvoke<4, 0>(x, n, l, s, c, ws, data);
        else
            CcDebugInvoke<8, 0>(x, n, l, s, c, ws, data);
    } else if (data.connectivity == 4) {
        if (data.tileHeight == 16)
            CcDebugInvoke<4, 16>(x, n, l, s, c, ws, data);
        else
            CcDebugInvoke<4, 32>(x, n, l, s, c, ws, data);
    } else if (data.height * data.width >= 1048576 && data.tileHeight == 32) {
        CcDebugInvoke<8, 32, true>(x, n, l, s, c, ws, data);
    } else {
        if (data.tileHeight == 16)
            CcDebugInvoke<8, 16>(x, n, l, s, c, ws, data);
        else
            CcDebugInvoke<8, 32>(x, n, l, s, c, ws, data);
    }
}

namespace {
struct Gm {
    uint8_t* p;
    explicit Gm(size_t bytes) : p(static_cast<uint8_t*>(AscendC::GmAlloc(bytes))) { std::memset(p, 0xa5, bytes); }
    ~Gm() { AscendC::GmFree(p); }
    Gm(const Gm&) = delete;
    Gm& operator=(const Gm&) = delete;
};
static uint32_t CcDebugTileHeight(uint32_t height, uint32_t width, uint32_t cores)
{
    if (height * width < 262144 || height < 32 || width < 32)
        return 32;
    const uint32_t columns = (width + 63) / 64;
    auto busiest = [=](uint32_t tileHeight) {
        const uint32_t tiles = ((height + tileHeight - 1) / tileHeight) * columns;
        auto prefix = [=](uint32_t tile) {
            const uint32_t y = std::min(height, tile / columns * tileHeight);
            return y * width + std::min(tileHeight, height - y) * std::min(width, tile % columns * 64);
        };
        uint32_t work = 0;
        for (uint32_t core = 0; core < cores; ++core)
            work = std::max(work, prefix(tiles * (core + 1) / cores) - prefix(tiles * core / cores));
        return work;
    };
    // Use valid pixel areas at the real contiguous partition boundaries. This
    // avoids treating a one-column/one-row edge tile like a full tile.
    return busiest(16) * 8 <= busiest(32) * 7 ? 16 : 32;
}

using Param = std::tuple<int, int, int, int, int>;
class CcStatsKernel : public testing::TestWithParam<Param> {};
TEST_P(CcStatsKernel, MatchesIndependentPixelBfs)
{
    const auto [h, w, conn, blocks, pattern] = GetParam();
    const int count = h * w, capacity = 1 + (conn == 4 ? (count + 1) / 2 : ((h + 1) / 2) * ((w + 1) / 2));
    std::vector<uint8_t> x(count);
    uint32_t random = 12345;
    for (int i = 0; i < count; ++i) {
        random = random * 1664525U + 1013904223U;
        x[i] = pattern == 0 ? 0 :
               pattern == 1 ? 255 :
               pattern == 2 ? ((i / w + i % w) % 2) * 17 :
               pattern == 15 || pattern == 16 || pattern == 20 || pattern == 21 || pattern == 22 ?
                              (random >> 31) * 127 :
               pattern == 18 ? random % 255 + 1 :
               pattern == 19 ? 255 :
                               (random >> 30) * 83;
    }
    if (pattern == 4) {
        for (int i = 0; i < count; ++i)
            x[i] = i % w >= 1 && i % w < w - 1 ? 255 : 0;
    }
    if (pattern == 5 || pattern == 6) {
        for (int i = 0; i < count; ++i) {
            const int y = i / w, xx = i % w;
            x[i] = pattern == 5 ? ((y % 2 == 0 || xx % 2 == 0) ? 253 : 0) :
                                  (((xx < 24 && xx % 3 == 0) || (xx >= 32 + y % 3 && xx < w - 2)) ? 11 : 0);
        }
    }
    if (pattern >= 7 && pattern <= 10) {
        for (int i = 0; i < count; ++i) {
            const int y = i / w, xx = i % w;
            const bool fg = pattern == 7 ? (y % 2 == 0 && xx % 2 == 0) :
                            pattern == 8 ? xx % 2 == 0 :
                            pattern == 9 ? xx % 4 == (y % 4) / 2 :
                                           xx == 63 + y % 2;
            x[i] = fg ? 27 : 0;
        }
    }
    if (pattern >= 11 && pattern <= 14) {
        std::fill(x.begin(), x.end(), 0);
        if (pattern == 11)
            x[(h / 2) * w + w / 2] = 2;
        else if (pattern == 12) {
            x[(h / 2) * w + 63] = 7;
            x[(h / 2) * w + 64] = 9;
        } else {
            x[(h / blocks - 1) * w + 63] = 3;
            x[h / blocks * w + (pattern == 13 ? 64 : 63)] = 11;
        }
    }
    if (pattern == 16)
        std::fill(x.begin() + (h / 2) * w, x.end(), 0);
    if (pattern == 19)
        x[(h / 2) * w + w / 2] = 0;
    if (pattern == 20) {
        for (int y = 64; y < 96; ++y)
            for (int xPos = 64; xPos < 128; ++xPos)
                x[y * w + xPos] = 255;
        for (int y = 96; y < 128; ++y)
            for (int xPos = 128; xPos < 192; ++xPos)
                x[y * w + xPos] = 0;
        for (int xPos = w - 3; xPos < w; ++xPos)
            x[(h - 1) * w + xPos] = 129;
    }
    if (pattern == 21 || pattern == 22) {
        for (int y = 0; y < h; ++y) {
            for (int xPos = 0; xPos < w; ++xPos) {
                if (pattern == 21 && xPos >= w / 2)
                    x[y * w + xPos] = 173;
                if (pattern == 22 && y < h / 2 && xPos < w / 2)
                    x[y * w + xPos] = 0;
                if (pattern == 22 && y >= h / 2 && xPos >= w / 2)
                    x[y * w + xPos] = 173;
            }
        }
    }
    if (pattern >= 23 && pattern <= 25) {
        // The common selector samples dense context, outside this patch. A
        // zero halo isolates the exact local-root count at tile(64,64).
        for (int i = 0; i < count; ++i) {
            random = random * 1664525U + 1013904223U;
            x[i] = (random >> 31) ? 173 : 0;
        }
        for (int y = 63; y <= 96; ++y)
            for (int xx = 63; xx <= 128; ++xx)
                x[y * w + xx] = 0;
        int remaining = pattern == 25 ? 1024 : pattern - 23 + 511;
        for (int y = 0; y < 32; ++y)
            for (int xx = 0; xx < 64; ++xx) {
                const bool chosen = conn == 4 ? (y + xx) % 2 == 0 : y % 2 == 0 && xx % 2 == 0;
                if (chosen && remaining > 0) {
                    x[(y + 64) * w + xx + 64] = 251;
                    --remaining;
                }
            }
    }
    if (pattern == 27 || pattern == 28) {
        std::fill(x.begin(), x.end(), pattern == 27 ? 173 : 0);
        x.back() = pattern == 27 ? 0 : 251;
    }
    if (pattern >= 50 && pattern <= 52) {
        std::fill(x.begin(), x.end(), 0);
        for (int i = 63; i <= 65; ++i)
            x[i] = 173;
        if (pattern >= 51) {
            x[0] = 1;
            x[1] = 255;
            for (int i = 127; i <= 129; ++i)
                x[i] = 128;
            x[count - 2] = 127;
            x[count - 1] = 251;
        }
        if (pattern == 52)
            x[count * 2 / 3] = 7;
    }
    // Exact run-limit boundaries and both uniform-prefix kinds. The
    // independent reference below still labels individual pixels by BFS.
    if (pattern >= 53 && pattern <= 58) {
        const int layout = (pattern - 53) / 2;
        const int runs = (pattern - 53) % 2 == 0 ? 8 : 9;
        std::fill(x.begin(), x.end(), layout == 2 ? 173 : 0);
        if (layout == 2) {
            for (int i = 0; i < runs - 1; ++i)
                x[128 + i * (count - 130) / (runs - 2)] = 0;
        } else {
            const int first = layout == 1 ? 128 : 0;
            for (int i = 0; i < runs; ++i) {
                const int pos = first + i * (count - 2 - first) / (runs - 1);
                x[pos] = 1;
                x[pos + 1] = 255;
            }
        }
    }
    if (pattern == 59 || pattern == 60) {
        std::fill(x.begin(), x.end(), pattern == 59 ? 0 : 173);
        for (int i = 128; i < count; ++i)
            x[i] = i % 2 ? 251 : 0;
    }
    if (pattern == 61 || pattern == 62) {
        std::fill(x.begin(), x.end(), pattern == 61 ? 0 : 173);
        x.back() = pattern == 61 ? 251 : 0;
    }
    // Independent pixel BFS, without run compression or stripe partitioning.
    std::vector<int> ref(count, 0), queue;
    int total = 1;
    for (int i = 0; i < count; ++i) {
        if (!x[i] || ref[i])
            continue;
        ref[i] = total;
        queue.assign(1, i);
        for (size_t head = 0; head < queue.size(); ++head) {
            const int y = queue[head] / w, xx = queue[head] % w;
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx) {
                    if ((dx == 0 && dy == 0) || (conn == 4 && std::abs(dx) + std::abs(dy) != 1))
                        continue;
                    int yy = y + dy, xxx = xx + dx;
                    if (yy < 0 || yy >= h || xxx < 0 || xxx >= w)
                        continue;
                    int j = yy * w + xxx;
                    if (x[j] && !ref[j]) {
                        ref[j] = total;
                        queue.push_back(j);
                    }
                }
        }
        ++total;
    }
    Gm input(count), num(4), labels(count * 4), stats(capacity * 20), centroids(capacity * 8);
    const int rows = conn == 8 ? (h + 1) / 2 : h;
    const uint64_t slots = static_cast<uint64_t>(rows) * (((w + 1) / 2 + 15) / 16 * 16);
    const uint64_t legacyBytes = CC_CONTROL_BYTES + rows * 64ULL + CC_ROW_NODE_PREFIX_BYTES +
                                 (slots + 1) * sizeof(CcRowNode) + slots * 8;
    uint64_t tileBytes = 0;
    // Kernel debug tests use explicit block counts; reserve either geometry.
    if (h * w >= 262144 && h >= 32 && w >= 32) {
        for (uint64_t tileHeight : {16ULL, 32ULL}) {
            const uint64_t tiles = ((h + tileHeight - 1) / tileHeight) * ((w + 63) / 64);
            const uint64_t tileStride = (64 * tileHeight / (conn == 4 ? 2 : 4) + 16) / 16 * 16;
            tileBytes = std::max(tileBytes, CC_CONTROL_BYTES + tiles * 64 +
                                                tiles * tileStride * (sizeof(CcRunNode) + 4) +
                                                (conn == 8 && h * w >= 1048576 ? tiles * (144 * tileHeight + 512) : 0));
        }
    }
    Gm ws(std::max(legacyBytes, tileBytes));
    Gm tiling(sizeof(ConnectedComponentsWithStatsTilingData));
    ConnectedComponentsWithStatsTilingData td{static_cast<uint32_t>(h), static_cast<uint32_t>(w),
                                              static_cast<uint32_t>(conn), static_cast<uint32_t>(capacity),
                                              CcDebugTileHeight(h, w, blocks)};
    std::memcpy(input.p, x.data(), count);
    std::memcpy(tiling.p, &td, sizeof(td));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(CcUnderTest, blocks, input.p, num.p, labels.p, stats.p, centroids.p, ws.p, tiling.p);
    ASSERT_EQ(*reinterpret_cast<int32_t*>(num.p), total);
    ASSERT_EQ(std::memcmp(input.p, x.data(), count), 0);
    const auto* out = reinterpret_cast<int32_t*>(labels.p);
    const auto* st = reinterpret_cast<int32_t*>(stats.p);
    const auto* ct = reinterpret_cast<float*>(centroids.p);
    std::vector<int> map(total, -1);
    map[0] = 0;
    for (int i = 0; i < count; ++i) {
        ASSERT_GE(out[i], 0);
        ASSERT_LT(out[i], total);
        ASSERT_EQ(out[i] == 0, x[i] == 0);
        if (map[out[i]] < 0)
            map[out[i]] = ref[i];
        ASSERT_EQ(map[out[i]], ref[i]);
    }
    auto sorted = map;
    std::sort(sorted.begin(), sorted.end());
    for (int k = 0; k < total; ++k)
        ASSERT_EQ(sorted[k], k);
    struct ReferenceStats {
        int left = INT32_MAX, top = INT32_MAX, right = -1, bottom = -1, area = 0;
        int64_t sx = 0, sy = 0;
    };
    // The reference still uses independent pixel BFS labels. Aggregate each
    // pixel once, so high-component-count large debug cases are practical.
    std::vector<ReferenceStats> referenceStats(total);
    for (int i = 0; i < count; ++i) {
        auto& r = referenceStats[ref[i]];
        r.left = std::min(r.left, i % w);
        r.top = std::min(r.top, i / w);
        r.right = std::max(r.right, i % w);
        r.bottom = std::max(r.bottom, i / w);
        ++r.area;
        r.sx += i % w;
        r.sy += i / w;
    }
    for (int k = 0; k < total; ++k) {
        const auto& r = referenceStats[map[k]];
        const int left = r.left, top = r.top, right = r.right, bottom = r.bottom, area = r.area;
        const int64_t sx = r.sx, sy = r.sy;
        EXPECT_EQ(st[k * 5], area ? left : -1);
        EXPECT_EQ(st[k * 5 + 1], top);
        EXPECT_EQ(st[k * 5 + 2], area ? right - left + 1 : 0);
        EXPECT_EQ(st[k * 5 + 3], area ? bottom - top + 1 : 0);
        EXPECT_EQ(st[k * 5 + 4], area);
        if (area) {
            EXPECT_NEAR(ct[k * 2], double(sx) / area, 1e-4 + 1e-6 * double(sx) / area);
            EXPECT_NEAR(ct[k * 2 + 1], double(sy) / area, 1e-4 + 1e-6 * double(sy) / area);
        } else {
            EXPECT_TRUE(std::isnan(ct[k * 2]));
            EXPECT_TRUE(std::isnan(ct[k * 2 + 1]));
        }
    }
    for (int k = total * 5; k < capacity * 5; ++k)
        EXPECT_EQ(st[k], 0);
    for (int k = total * 2; k < capacity * 2; ++k)
        EXPECT_EQ(ct[k], 0);
}
std::vector<Param> Parameters()
{
    std::vector<Param> result;
    for (auto shape : std::vector<std::tuple<int, int, int>>{{3, 3, 1}, {9, 67, 1}, {65, 67, 4}, {7, 129, 3}})
        for (int conn : {4, 8})
            for (int pattern = 0; pattern < 4; ++pattern)
                result.emplace_back(std::get<0>(shape), std::get<1>(shape), conn, std::get<2>(shape), pattern);
    result.emplace_back(9, 67, 4, 1, 4);
    result.emplace_back(65, 67, 8, 4, 4);
    for (int conn : {4, 8})
        for (int pattern : {5, 6})
            result.emplace_back(65, 129, conn, 4, pattern);
    for (int conn : {4, 8})
        for (int pattern : {7, 8, 9, 10})
            result.emplace_back(65, 131, conn, 4, pattern);
    for (int conn : {4, 8})
        for (int pattern : {0, 11, 12, 13, 14})
            result.emplace_back(1024, 1024, conn, 4, pattern);
    // These execute production hybrid branches, not just the small-image fallback.
    result.emplace_back(512, 512, 8, 40, 15);  // 16-row tiles, continuous ownership
    result.emplace_back(512, 512, 8, 4, 15);   // 32-row tiles, explicit debug core count
    result.emplace_back(512, 512, 4, 40, 16);  // 16-row tiles, skew/cyclic ownership
    result.emplace_back(1024, 1024, 4, 4, 15); // 4-connected large tile graph
    result.emplace_back(1024, 1024, 8, 4, 18); // mixed bytes, uniform binary foreground
    result.emplace_back(1025, 1025, 8, 4, 19); // shared samples agree, full probe rejects
    result.emplace_back(512, 512, 8, 40, 20);  // 16-row local uniform rectangles
    result.emplace_back(1025, 1027, 4, 4, 20); // 32-row rectangles and1x3 partial corner
    result.emplace_back(512, 512, 8, 40, 21);  // partial foreground columns, short tile
    result.emplace_back(1025, 1027, 4, 4, 22); // quadrants and odd tails
    result.emplace_back(1024, 1024, 8, 4, 22); // quadrants, tall tile
    result.emplace_back(256, 1024, 8, 40, 21);
    result.emplace_back(128, 2048, 8, 40, 22);
    result.emplace_back(560, 512, 8, 40, 21);
    result.emplace_back(576, 512, 8, 40, 21);
    for (int conn : {4, 8})
        for (int pattern = 23; pattern <= (conn == 4 ? 25 : 24); ++pattern)
            result.emplace_back(1025, 1027, conn, 4, pattern);
    // Narrow rows, odd tails and full-looking endpoint samples with an
    // interior hole exercise the flat-scan proof and its ordinary fallback.
    for (int conn : {4, 8})
        for (auto shape : {std::pair<int, int>{4096, 1}, {129, 33}})
            for (int pattern : {0, 18, 19})
                result.emplace_back(shape.first, shape.second, conn, 4, pattern);
    result.emplace_back(1024, 1024, 4, 4, 2); // dense isolated foreground, Gather output
    result.emplace_back(1025, 1027, 8, 4, 7); // isolated output with odd width/height
    for (int conn : {4, 8})
        for (int length : {255, 256, 4095, 4096})
            for (bool vertical : {false, true})
                for (int pattern : {0, 2, 3, 18, 19})
                    result.emplace_back(vertical ? length : 1, vertical ? 1 : length, conn, length < 256 ? 1 : 4,
                                        pattern);
    // At16 cores,2047/2048/2049 straddle the128-pixel per-core mask threshold.
    for (int conn : {4, 8})
        for (int length : {2047, 2048, 2049})
            for (bool vertical : {false, true})
                for (int pattern : {3, 18, 19})
                    result.emplace_back(vertical ? length : 1, vertical ? 1 : length, conn, 16, pattern);
    // Full-line proof includes the remainder after the first128 pixels,
    // an interior hole, odd-length vector padding and both orientations.
    for (int conn : {4, 8})
        for (int length : {257, 2049})
            for (bool vertical : {false, true})
                for (int pattern : {0, 18, 19})
                    result.emplace_back(vertical ? length : 1, vertical ? 1 : length, conn, 16, pattern);
    // Both size gates, a nonaligned remainder and disagreement only at the
    // final byte: the first128-byte proof alone must never accept these.
    for (auto shape : std::vector<std::pair<int, int>>{{15, 17}, {16, 16}, {17, 17}, {63, 65}, {64, 64}, {17, 241}})
        for (int conn : {4, 8})
            for (int pattern : {0, 18, 19, 27, 28})
                result.emplace_back(shape.first, shape.second, conn, 4, pattern);
    // One/four/five runs, 64-bit word seams, end pixels and both axes.
    for (int length : {257, 2049, 4096})
        for (bool vertical : {false, true})
            for (int conn : {4, 8})
                for (int pattern : {50, 51, 52})
                    result.emplace_back(vertical ? length : 1, vertical ? 1 : length, conn, 16, pattern);
    // Static matrix dispatch on either side of the exact million-pixel gate.
    for (auto shape : {std::pair<int, int>{1023, 1025}, {1024, 1024}})
        for (int pattern : {0, 3, 18})
            result.emplace_back(shape.first, shape.second, 8, 4, pattern);
    for (int length : {256, 257, 383, 384, 4095, 4096})
        for (bool vertical : {false, true})
            for (int conn : {4, 8})
                for (int pattern = 53; pattern <= 62; ++pattern)
                    result.emplace_back(vertical ? length : 1, vertical ? 1 : length, conn, 16, pattern);
    return result;
}
INSTANTIATE_TEST_SUITE_P(Production, CcStatsKernel, testing::ValuesIn(Parameters()));
} // namespace
