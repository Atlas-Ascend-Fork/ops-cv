/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CONNECTED_COMPONENTS_WITH_STATS_TILE_H
#define CONNECTED_COMPONENTS_WITH_STATS_TILE_H
#include "kernel_operator.h"
#include "connected_components_with_stats_tiling_data.h"
namespace CcStats {
using namespace AscendC;
// Reuses the caller's output staging storage before component output starts.
template <uint32_t CONNECTIVITY, uint32_t HEIGHT = 32, bool PAIR_MATRIX = false>
class TileEngine {
    static_assert(CONNECTIVITY == 4 || CONNECTIVITY == 8, "Connectivity specialization");
    static_assert(HEIGHT == 16 || HEIGHT == 32, "Tile height specialization");
    static constexpr uint32_t conn = CONNECTIVITY;
    static_assert(sizeof(CcRunNode) == 40, "Tile arena requires the 40B node layout");
    static_assert(CC_STATS_BATCH * 20 >= 68064 && CC_STATS_BATCH * 8 >= 32768, "Tile arena budget");
    static constexpr uint32_t TILE_W = 64, TILE_H = HEIGHT, LOCAL_STRIDE = 32, BATCH = CC_STATS_BATCH;
    static constexpr uint32_t RUN_WORDS = TILE_W * TILE_H / 2;
    static constexpr uint32_t EDGE_WORDS = 2 * (TILE_W + TILE_H);
    GlobalTensor<uint32_t> pairLabelsGm;
    GlobalTensor<int32_t> boundaries;
    GlobalTensor<uint64_t> savedMasks;
    GlobalTensor<uint8_t> image, nodeBytes;
    GlobalTensor<int32_t> number, labels, stats;
    GlobalTensor<float> centroids;
    GlobalTensor<uint64_t> anchor;
    LocalTensor<uint8_t> tileInput, denseBytes;
    LocalTensor<half> tileHalf;
    LocalTensor<uint64_t> masks;
    LocalTensor<uint32_t> localParents, localCounts, pixels;
    LocalTensor<uint64_t> localWords, denseWords;
    LocalTensor<int32_t> stat, edgeA, edgeB, offsets;
    LocalTensor<float> centroid;
    __ubuf__ CcRunNode* localNodes;
    __ubuf__ uint32_t *parentData, *countData, *pixelData;
    __ubuf__ uint64_t* maskData;
    __ubuf__ uint64_t *localData, *denseData;
    __ubuf__ int32_t *edgeDataA, *edgeDataB;
    __gm__ CcRunNode* nodes;
    __gm__ uint32_t* parents;
    __gm__ uint32_t* meta;
    GM_ADDR control;
    uint32_t H, W, capacity, core, cores, cols, rows, tiles, stride, firstTile, lastTile, tileStep;
    uint32_t ox, oy, tw, th;
    __aicore__ inline bool UsePairMatrix() const { return conn == 8 && PAIR_MATRIX; }
    template <HardEvent E>
    __aicore__ inline void Fence()
    {
        SetFlag<E>(EVENT_ID0);
        WaitFlag<E>(EVENT_ID0);
    }
    __aicore__ inline uint32_t Min(uint32_t a, uint32_t b) { return a < b ? a : b; }
    __aicore__ inline uint32_t Max(uint32_t a, uint32_t b) { return a > b ? a : b; }
    __aicore__ inline __gm__ uint32_t* Header(uint32_t c)
    {
        return reinterpret_cast<__gm__ uint32_t*>(control + c * 128 + 64);
    }
    __aicore__ inline void Barrier()
    {
        // DMA and vector producers have already waited on their scalar-consumer
        // events. Publish scalar GM writes before peer cores read this phase.
        DataCacheCleanAndInvalid<uint64_t, CacheLine::ENTIRE_DATA_CACHE>(anchor);
        if (cores > 1) {
            SyncAll();
        }
    }
    template <typename P>
    __aicore__ inline void Empty(P n)
    {
        n->size = 1;
        n->left = 65535;
        n->top = 65535;
        n->right = 0;
        n->bottom = 0;
        n->area = 0;
        n->start = 0;
        n->length = 0;
        n->label = 0;
        n->sumX = 0;
        n->sumY = 0;
    }
    template <typename P>
    __aicore__ inline void Merge(P a, P b)
    {
        a->area += b->area;
        a->left = Min(a->left, b->left);
        a->top = Min(a->top, b->top);
        a->right = Max(a->right, b->right);
        a->bottom = Max(a->bottom, b->bottom);
        a->sumX += b->sumX;
        a->sumY += b->sumY;
    }
    __aicore__ inline uint64_t Range(uint32_t a, uint32_t b)
    {
        return (~0ULL << a) & (b == 64 ? ~0ULL : (1ULL << b) - 1);
    }
    __aicore__ inline uint32_t Low(uint64_t v)
    {
        return 63 - static_cast<uint32_t>(CountLeadingZero(static_cast<uint64_t>(v & (0ULL - v))));
    }
    __aicore__ inline uint64_t RowMask(uint32_t y) { return y < th ? maskData[y] & Range(0, tw) : 0; }
    __aicore__ inline void AddBackgroundBounds(uint64_t bits, uint32_t y)
    {
        if (!bits || y >= th)
            return;
        const uint32_t lo = Low(bits), hi = 63 - static_cast<uint32_t>(CountLeadingZero(bits));
        localNodes[0].left = Min(localNodes[0].left, ox + lo);
        localNodes[0].right = Max(localNodes[0].right, ox + hi);
        localNodes[0].top = Min(localNodes[0].top, oy + y);
        localNodes[0].bottom = Max(localNodes[0].bottom, oy + y);
    }
    __aicore__ inline void AddLocalRun(__ubuf__ CcRunNode* n, uint32_t a, uint32_t b, uint32_t y)
    {
        const uint32_t length = b - a;
        n->area += length;
        n->left = Min(n->left, ox + a);
        n->right = Max(n->right, ox + b - 1);
        n->top = Min(n->top, oy + y);
        n->bottom = Max(n->bottom, oy + y);
        n->sumX += static_cast<uint64_t>(2 * ox + a + b - 1) * length / 2;
        n->sumY += static_cast<uint64_t>(oy + y) * length;
    }
    __aicore__ inline void AddPairMask(__ubuf__ CcRunNode* n, uint64_t top, uint64_t bottom, uint32_t a, uint32_t b,
                                       uint32_t y)
    {
        const uint64_t mask = Range(a, b), v = top & bottom & mask;
        const uint32_t length = b - a;
        const uint32_t upper = GetBitCount<1>(static_cast<uint64_t>(top & mask));
        const uint32_t extra = GetBitCount<1>(static_cast<uint64_t>(v));
        const uint32_t count = length + extra, lower = count - upper;
        uint32_t sx = 0;
        if (v) {
            const uint32_t lo = Low(v), hi = 63 - static_cast<uint32_t>(CountLeadingZero(static_cast<uint64_t>(v)));
            if (extra == hi - lo + 1)
                sx = (lo + hi) * extra / 2;
            else
                sx = GetBitCount<1>(static_cast<uint64_t>(v & 0xaaaaaaaaaaaaaaaaULL)) +
                     2 * GetBitCount<1>(static_cast<uint64_t>(v & 0xccccccccccccccccULL)) +
                     4 * GetBitCount<1>(static_cast<uint64_t>(v & 0xf0f0f0f0f0f0f0f0ULL)) +
                     8 * GetBitCount<1>(static_cast<uint64_t>(v & 0xff00ff00ff00ff00ULL)) +
                     16 * GetBitCount<1>(v & 0xffff0000ffff0000ULL) + 32 * GetBitCount<1>(v & 0xffffffff00000000ULL);
        }
        n->area += count;
        n->left = Min(n->left, ox + a);
        n->right = Max(n->right, ox + b - 1);
        n->top = Min(n->top, oy + y + (upper ? 0 : 1));
        n->bottom = Max(n->bottom, oy + y + (lower ? 1 : 0));
        n->sumX += ox * count + (a + b - 1) * length / 2 + sx;
        n->sumY += (oy + y) * count + lower;
    }
    __aicore__ inline uint32_t LocalFind(uint32_t id)
    {
        while (true) {
            const uint32_t p = parentData[id];
            if (p == id)
                return id;
            const uint32_t q = parentData[p];
            if (q == p)
                return p;
            parentData[id] = q;
            id = q;
        }
    }
    __aicore__ inline uint32_t LocalUnion(uint32_t a, uint32_t b)
    {
        a = LocalFind(a);
        b = LocalFind(b);
        if (a == b)
            return a;
        if (localNodes[a].size < localNodes[b].size || (localNodes[a].size == localNodes[b].size && a > b)) {
            uint32_t t = a;
            a = b;
            b = t;
        }
        parentData[b] = a;
        localNodes[a].size += localNodes[b].size;
        Merge(localNodes + a, localNodes + b);
        return a;
    }
    __aicore__ inline void LoadTile(uint32_t tile)
    {
        ox = tile % cols * TILE_W;
        oy = tile / cols * TILE_H;
        tw = Min(TILE_W, W - ox);
        th = Min(TILE_H, H - oy);
        // Only the final tile row can have unused UB rows. Keep the vector
        // conversion's whole input defined even though these masks are ignored.
        Fence<HardEvent::S_V>();
        if (th < TILE_H || tw < TILE_W) {
            Duplicate(tileInput.ReinterpretCast<int16_t>(), static_cast<int16_t>(0), TILE_W * TILE_H / 2);
            Fence<HardEvent::V_MTE2>();
        }
        DataCopyExtParams p{static_cast<uint16_t>(th), tw, W - tw, (64 - (tw + 31) / 32 * 32) / 32, 0};
        DataCopyPadExtParams<uint8_t> pad{true, 0, static_cast<uint8_t>((32 - tw % 32) % 32), 0};
        DataCopyPad(tileInput, image[oy * W + ox], p, pad);
        Fence<HardEvent::MTE2_V>();
        Cast(tileHalf, tileInput, RoundMode::CAST_NONE, TILE_W * TILE_H);
        PipeBarrier<PIPE_V>();
        CompareScalar(masks.ReinterpretCast<uint8_t>(), tileHalf, static_cast<half>(0), CMPMODE::NE, TILE_W * TILE_H);
        Duplicate(pixels.ReinterpretCast<int32_t>(), static_cast<int32_t>(0), TILE_W * TILE_H);
        Fence<HardEvent::V_S>();
    }
    __aicore__ inline void Rectangle(__ubuf__ CcRunNode* n)
    {
        Empty(n);
        n->left = ox;
        n->top = oy;
        n->right = ox + tw - 1;
        n->bottom = oy + th - 1;
        n->area = tw * th;
        n->sumX = static_cast<uint64_t>(n->area) * (2 * ox + tw - 1) / 2;
        n->sumY = static_cast<uint64_t>(n->area) * (2 * oy + th - 1) / 2;
    }
    __aicore__ inline bool UniformTile()
    {
        const uint64_t first = RowMask(0);
        if (first != 0 && first != Range(0, tw))
            return false;
        for (uint32_t r = 1; r < th; ++r)
            if (RowMask(r) != first)
                return false;
        const uint32_t scale = conn == 8 ? 2 : 1, logicalRows = (th + scale - 1) / scale;
        if (!first) {
            Rectangle(localNodes);
            for (uint32_t y = 0; y < logicalRows; ++y)
                countData[y] = 0;
        } else {
            Empty(localNodes);
            Rectangle(localNodes + 1);
            for (uint32_t y = 0; y < logicalRows; ++y) {
                const uint32_t id = 1 + y * LOCAL_STRIDE;
                parentData[id] = 1;
                countData[y] = 1;
                localNodes[id].start = 0;
                localNodes[id].length = tw;
            }
        }
        return true;
    }
    __aicore__ inline void LabelLocal()
    {
        if (UniformTile())
            return;
        Empty(localNodes);
        const uint32_t scale = conn == 8 ? 2 : 1, logicalRows = (th + scale - 1) / scale;
        for (uint32_t y = 0; y < logicalRows; ++y) {
            const uint64_t top = RowMask(y * scale), bottom = scale == 2 ? RowMask(y * scale + 1) : 0;
            AddBackgroundBounds(~top & Range(0, tw), y * scale);
            if (scale == 2)
                AddBackgroundBounds(~bottom & Range(0, tw), y * scale + 1);
            const uint64_t bits = top | bottom;
            uint64_t scan = bits;
            uint32_t count = 0, previous = 0;
            while (scan) {
                const uint32_t a = Low(scan);
                const uint64_t zeros = ~bits & (~0ULL << a);
                const uint32_t b = zeros ? Min(tw, Low(zeros)) : tw;
                scan &= ~Range(a, b);
                const uint32_t id = 1 + y * LOCAL_STRIDE + count++;
                uint32_t root = 0;
                if (y) {
                    const uint32_t priorCount = countData[y - 1];
                    while (previous < priorCount) {
                        const uint32_t q = 1 + (y - 1) * LOCAL_STRIDE + previous;
                        const uint32_t end = localNodes[q].start + localNodes[q].length;
                        if (conn == 8 ? end >= a : end > a)
                            break;
                        ++previous;
                    }
                    for (uint32_t j = previous; j < priorCount; ++j) {
                        const uint32_t q = 1 + (y - 1) * LOCAL_STRIDE + j;
                        const uint32_t first = localNodes[q].start, end = first + localNodes[q].length;
                        if (conn == 8 ? first > b : first >= b)
                            break;
                        if (conn == 8) {
                            const uint64_t prior = RowMask(y * scale - 1) & Range(first, end);
                            if (!(top & Range(a, b) & (prior | (prior << 1) | (prior >> 1))))
                                continue;
                        }
                        root = root ? LocalUnion(root, q) : LocalFind(q);
                    }
                }
                if (!root) {
                    root = id;
                    Empty(localNodes + id);
                }
                localNodes[id].start = a;
                localNodes[id].length = b - a;
                parentData[id] = root;
                if (scale == 2)
                    AddPairMask(localNodes + root, top, bottom, a, b, y * scale);
                else
                    AddLocalRun(localNodes + root, a, b, y);
            }
            countData[y] = count;
        }
    }
    __aicore__ inline void CopyDense(uint32_t slot, uint32_t id)
    {
        for (uint32_t q = 0; q < 5; ++q)
            denseData[slot * 5 + q] = localData[id * 5 + q];
    }
    __aicore__ inline void StorePixels()
    {
        Fence<HardEvent::S_MTE3>();
        DataCopyExtParams p{static_cast<uint16_t>(th), tw * 4, (256 - (tw * 4 + 31) / 32 * 32) / 32, (W - tw) * 4, 0};
        DataCopyPad(labels[oy * W + ox], pixels.ReinterpretCast<int32_t>(), p);
        Fence<HardEvent::MTE3_S>();
    }
    __aicore__ inline void StoreDense(uint32_t first, uint32_t count)
    {
        Fence<HardEvent::S_MTE3>();
        DataCopyExtParams p{1, count * static_cast<uint32_t>(sizeof(CcRunNode)), 0, 0, 0};
        DataCopyPad(nodeBytes[first * sizeof(CcRunNode)], denseBytes, p);
        Fence<HardEvent::MTE3_S>();
    }
    __aicore__ inline void CommitPairs(uint32_t tile, uint32_t base, uint32_t logicalRows)
    {
        auto pairs = denseBytes.ReinterpretCast<int32_t>();
        auto* pairData = reinterpret_cast<__ubuf__ int32_t*>(pairs.GetPhyAddr());
        Fence<HardEvent::S_V>();
        Duplicate(pairs, static_cast<int32_t>(0), RUN_WORDS);
        Duplicate(pixels.ReinterpretCast<int32_t>(), static_cast<int32_t>(0), EDGE_WORDS);
        Fence<HardEvent::V_S>();
        for (uint32_t y = 0; y < logicalRows; ++y) {
            for (uint32_t j = 0; j < countData[y]; ++j) {
                const uint32_t id = 1 + y * LOCAL_STRIDE + j;
                const uint32_t label = localNodes[LocalFind(id)].label - base;
                const uint32_t first = localNodes[id].start, last = first + localNodes[id].length;
                for (uint32_t x = first; x < last; ++x)
                    pairData[y * TILE_W + x] = label;
            }
        }
        const uint64_t top = RowMask(0), bottom = RowMask(th - 1);
        for (uint32_t x = 0; x < tw; ++x) {
            if ((top >> x) & 1)
                pixelData[x] = base + pairData[x];
            if ((bottom >> x) & 1)
                pixelData[TILE_W + x] = base + pairData[(th - 1) / 2 * TILE_W + x];
        }
        for (uint32_t r = 0; r < th; ++r) {
            const uint64_t mask = RowMask(r);
            if (mask & 1)
                pixelData[2 * TILE_W + r] = base + pairData[r / 2 * TILE_W];
            if ((mask >> (tw - 1)) & 1)
                pixelData[2 * TILE_W + TILE_H + r] = base + pairData[r / 2 * TILE_W + tw - 1];
        }
        meta[tile * 16 + 1] = 0;
        meta[tile * 16 + 2] = localNodes[0].area;
        Fence<HardEvent::S_MTE3>();
        DataCopyExtParams pairCopy{1, RUN_WORDS * 4, 0, 0, 0};
        DataCopyExtParams edgeCopy{1, EDGE_WORDS * 4, 0, 0, 0};
        DataCopyExtParams maskCopy{1, TILE_H * 8, 0, 0, 0};
        DataCopyPad(pairLabelsGm[tile * RUN_WORDS], pairs.ReinterpretCast<uint32_t>(), pairCopy);
        DataCopyPad(boundaries[tile * EDGE_WORDS], pixels.ReinterpretCast<int32_t>(), edgeCopy);
        DataCopyPad(savedMasks[tile * TILE_H], masks, maskCopy);
        Fence<HardEvent::MTE3_S>();
    }
    __aicore__ inline void CommitTile(uint32_t tile)
    {
        const uint32_t base = tile * stride, scale = conn == 8 ? 2 : 1, logicalRows = (th + scale - 1) / scale;
        uint32_t count = 0, staged = 1, firstDense = 0;
        uint32_t foregroundArea = 0;
        uint64_t foregroundX = 0, foregroundY = 0;
        CopyDense(0, 0);
        for (uint32_t y = 0; y < logicalRows; ++y) {
            for (uint32_t j = 0; j < countData[y]; ++j) {
                const uint32_t id = 1 + y * LOCAL_STRIDE + j;
                if (parentData[id] == id) {
                    foregroundArea += localNodes[id].area;
                    foregroundX += localNodes[id].sumX;
                    foregroundY += localNodes[id].sumY;
                    const uint32_t label = base + ++count;
                    localNodes[id].label = label;
                    parents[label] = label;
                    CopyDense(staged++, id);
                    if (staged == 512) {
                        StoreDense(base + firstDense, staged);
                        firstDense += staged;
                        staged = 0;
                    }
                }
            }
        }
        // Foreground root sets partition all foreground pixels. Subtract
        // their exact integer moments from the complete valid rectangle.
        const uint32_t tileArea = tw * th;
        localNodes[0].area = tileArea - foregroundArea;
        localNodes[0].sumX = static_cast<uint64_t>(tileArea) * (2 * ox + tw - 1) / 2 - foregroundX;
        localNodes[0].sumY = static_cast<uint64_t>(tileArea) * (2 * oy + th - 1) / 2 - foregroundY;
        if (firstDense == 0) {
            CopyDense(0, 0);
            StoreDense(base, staged);
        } else {
            // A graph with511 or more roots already flushed the initial
            // batch. Finish pending foreground records before reusing slot0.
            if (staged)
                StoreDense(base + firstDense, staged);
            CopyDense(0, 0);
            StoreDense(base, 1);
        }
        meta[tile * 16] = count;
        if (UsePairMatrix()) {
            CommitPairs(tile, base, logicalRows);
        } else if (conn == 8) {
            // Dense root records have completed their GM transfer. Reuse that
            // arena for one OR-label row per image pair, then duplicate rows
            // through Gather and apply the original binary image mask.
            Fence<HardEvent::S_V>();
            Duplicate(denseBytes.ReinterpretCast<int32_t>(), static_cast<int32_t>(0), TILE_W * TILE_H / 2);
            Fence<HardEvent::V_S>();
            auto* pairLabels = reinterpret_cast<__ubuf__ uint32_t*>(denseBytes.GetPhyAddr());
            for (uint32_t y = 0; y < logicalRows; ++y) {
                for (uint32_t j = 0; j < countData[y]; ++j) {
                    const uint32_t id = 1 + y * LOCAL_STRIDE + j;
                    const uint32_t label = localNodes[LocalFind(id)].label;
                    const uint32_t first = localNodes[id].start, last = first + localNodes[id].length;
                    for (uint32_t x = first; x < last; ++x)
                        pairLabels[y * TILE_W + x] = label;
                }
            }
            Fence<HardEvent::S_V>();
            Gather(pixels, denseBytes.ReinterpretCast<uint32_t>(), offsets.ReinterpretCast<uint32_t>(), 0,
                   TILE_W * TILE_H);
            PipeBarrier<PIPE_V>();
            Select(pixels.ReinterpretCast<float>(), masks.ReinterpretCast<uint8_t>(), pixels.ReinterpretCast<float>(),
                   0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, TILE_W * TILE_H);
            Fence<HardEvent::V_S>();
        } else {
            for (uint32_t y = 0; y < logicalRows; ++y) {
                for (uint32_t j = 0; j < countData[y]; ++j) {
                    const uint32_t id = 1 + y * LOCAL_STRIDE + j, label = localNodes[LocalFind(id)].label;
                    const uint32_t a = localNodes[id].start, b = a + localNodes[id].length;
                    for (uint32_t r = y * scale; r < Min(th, (y + 1) * scale); ++r) {
                        const uint64_t mask = RowMask(r);
                        for (uint32_t x = a; x < b; ++x)
                            if ((mask >> x) & 1)
                                pixelData[r * TILE_W + x] = label;
                    }
                }
            }
        }
        if (!UsePairMatrix())
            StorePixels();
    }
    __aicore__ inline uint32_t Find(uint32_t id)
    {
        while (true) {
            const uint32_t p = parents[id];
            if (p == id)
                return id;
            const uint32_t q = parents[p];
            if (q == p)
                return p;
            parents[id] = q;
            id = q;
        }
    }
    __aicore__ inline void Unite(uint32_t a, uint32_t b)
    {
        if (!a || !b)
            return;
        a = Find(a);
        b = Find(b);
        if (a == b)
            return;
        if (nodes[a].size < nodes[b].size || (nodes[a].size == nodes[b].size && a > b)) {
            uint32_t t = a;
            a = b;
            b = t;
        }
        parents[b] = a;
        nodes[a].size += nodes[b].size;
        Merge(nodes + a, nodes + b);
    }
    __aicore__ inline void Edge(uint32_t a, uint32_t b, uint32_t& lastA, uint32_t& lastB)
    {
        if (a != lastA || b != lastB) {
            Unite(a, b);
            if (conn == 8) {
                Unite(a, lastB);
                Unite(lastA, b);
            }
        }
        lastA = a;
        lastB = b;
    }
    __aicore__ inline void Horizontal(uint32_t y, uint32_t left, uint32_t right)
    {
        const uint32_t len = right - left;
        if (UsePairMatrix()) {
            const uint32_t a = ((y / TILE_H - 1) * cols + left / TILE_W) * EDGE_WORDS + TILE_W;
            const uint32_t b = (y / TILE_H * cols + left / TILE_W) * EDGE_WORDS;
            DataCopyExtParams p{static_cast<uint16_t>((len + TILE_W - 1) / TILE_W), TILE_W * 4,
                                (EDGE_WORDS - TILE_W) * 4, 0, 0};
            DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
            DataCopyPad(edgeA, boundaries[a], p, pad);
            DataCopyPad(edgeB, boundaries[b], p, pad);
            Fence<HardEvent::MTE2_S>();
            uint32_t lastA = 0, lastB = 0;
            for (uint32_t x = 0; x < len; ++x)
                Edge(edgeDataA[x], edgeDataB[x], lastA, lastB);
            return;
        }
        DataCopyExtParams p{1, len * 4, 0, 0, 0};
        DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
        DataCopyPad(edgeA, labels[(y - 1) * W + left], p, pad);
        DataCopyPad(edgeB, labels[y * W + left], p, pad);
        Fence<HardEvent::MTE2_S>();
        uint32_t lastA = 0, lastB = 0;
        for (uint32_t x = 0; x < len; ++x)
            Edge(edgeDataA[x], edgeDataB[x], lastA, lastB);
    }
    __aicore__ inline void Vertical(uint32_t x, uint32_t top, uint32_t bottom)
    {
        uint32_t lastA = 0, lastB = 0;
        if (UsePairMatrix()) {
            const uint32_t len = bottom - top;
            const uint32_t tile = top / TILE_H * cols + x / TILE_W;
            const uint32_t a = (tile - 1) * EDGE_WORDS + 2 * TILE_W + TILE_H;
            const uint32_t b = tile * EDGE_WORDS + 2 * TILE_W;
            DataCopyExtParams p{static_cast<uint16_t>((len + TILE_H - 1) / TILE_H), TILE_H * 4,
                                (cols * EDGE_WORDS - TILE_H) * 4, 0, 0};
            DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
            DataCopyPad(edgeA, boundaries[a], p, pad);
            DataCopyPad(edgeB, boundaries[b], p, pad);
            Fence<HardEvent::MTE2_S>();
            for (uint32_t y = 0; y < len; ++y)
                Edge(edgeDataA[y], edgeDataB[y], lastA, lastB);
            return;
        }
        for (uint32_t y = top; y < bottom; y += 512) {
            const uint32_t len = Min(512, bottom - y);
            DataCopyExtParams p{static_cast<uint16_t>(len), 4, (W - 1) * 4, 0, 0};
            DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
            DataCopyPad(edgeA, labels[y * W + x - 1], p, pad);
            DataCopyPad(edgeB, labels[y * W + x], p, pad);
            Fence<HardEvent::MTE2_S>();
            // Each 4B column element occupies a 32B UB block. Keep the previous
            // pair across DMA batches to include diagonal edges at batch cuts.
            for (uint32_t q = 0; q < len; ++q)
                Edge(edgeDataA[q * 8], edgeDataB[q * 8], lastA, lastB);
        }
    }
    __aicore__ inline void MergeTiles()
    {
        uint32_t sx = 1, sy = 1;
        while (sx < cols || sy < rows) {
            if (sx < cols) {
                const uint32_t gx = (cols + 2 * sx - 1) / (2 * sx), gy = (rows + sy - 1) / sy;
                for (uint32_t g = core; g < gx * gy; g += cores) {
                    const uint32_t tx = g % gx * 2 * sx, ty = g / gx * sy;
                    if (tx + sx >= cols)
                        continue;
                    Vertical((tx + sx) * TILE_W, ty * TILE_H, Min(H, (ty + sy) * TILE_H));
                    Merge(nodes + (ty * cols + tx) * stride, nodes + (ty * cols + tx + sx) * stride);
                }
                Barrier();
                sx *= 2;
            }
            if (sy < rows) {
                const uint32_t gx = (cols + sx - 1) / sx, gy = (rows + 2 * sy - 1) / (2 * sy);
                for (uint32_t g = core; g < gx * gy; g += cores) {
                    const uint32_t tx = g % gx * sx, ty = g / gx * 2 * sy;
                    if (ty + sy >= rows)
                        continue;
                    Horizontal((ty + sy) * TILE_H, tx * TILE_W, Min(W, (tx + sx) * TILE_W));
                    Merge(nodes + (ty * cols + tx) * stride, nodes + ((ty + sy) * cols + tx) * stride);
                }
                Barrier();
                sy *= 2;
            }
        }
    }
    __aicore__ inline void CountRoots()
    {
        uint32_t count = 0;
        for (uint32_t t = firstTile; t < lastTile; t += tileStep) {
            for (uint32_t j = 1; j <= meta[t * 16]; ++j) {
                const uint32_t id = t * stride + j;
                uint32_t root = id;
                // Cross-core paths are read-only; mutate only this tile's IDs.
                while (parents[root] != root)
                    root = parents[root];
                parents[id] = root;
                count += root == id;
            }
        }
        Header(core)[0] = count;
    }
    template <typename T>
    __aicore__ inline void Store(GlobalTensor<T> dst, LocalTensor<T> src, uint32_t count)
    {
        Fence<HardEvent::S_MTE3>();
        DataCopyExtParams p{1, count * static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
        DataCopyPad(dst, src, p);
        Fence<HardEvent::MTE3_S>();
    }
    __aicore__ inline void Prefix()
    {
        if (core)
            return;
        uint32_t total = 1;
        for (uint32_t c = 0; c < cores; ++c) {
            Header(c)[1] = total;
            total += Header(c)[0];
        }
        Header(0)[2] = total;
        stat.SetValue(0, total);
        Store(number, stat, 1);
    }
    __aicore__ inline void ClearTail()
    {
        const uint32_t valid = Header(0)[2];
        const uint32_t a = valid + static_cast<uint64_t>(capacity - valid) * core / cores;
        const uint32_t b = valid + static_cast<uint64_t>(capacity - valid) * (core + 1) / cores;
        if (a == b)
            return;
        Fence<HardEvent::S_V>();
        Duplicate(stat, static_cast<int32_t>(0), Min(BATCH, b - a) * 5);
        Duplicate(centroid, 0.0f, Min(BATCH, b - a) * 2);
        Fence<HardEvent::V_S>();
        for (uint32_t i = a; i < b; i += BATCH) {
            const uint32_t n = Min(BATCH, b - i);
            Store(stats[i * 5], stat, n * 5);
            Store(centroids[i * 2], centroid, n * 2);
        }
    }
    __aicore__ inline void Stage(__gm__ CcRunNode* n, uint32_t slot)
    {
        const uint32_t area = n->area;
        stat.SetValue(slot * 5, area ? static_cast<int32_t>(n->left) : -1);
        stat.SetValue(slot * 5 + 1, area ? static_cast<int32_t>(n->top) : 0x7fffffff);
        stat.SetValue(slot * 5 + 2, area ? n->right - n->left + 1 : 0);
        stat.SetValue(slot * 5 + 3, area ? n->bottom - n->top + 1 : 0);
        stat.SetValue(slot * 5 + 4, area);
        if (area) {
            const float x = static_cast<float>(static_cast<int32_t>(n->sumX >> 16)) * 65536.0f +
                            static_cast<float>(static_cast<int32_t>(n->sumX & 65535));
            const float y = static_cast<float>(static_cast<int32_t>(n->sumY >> 16)) * 65536.0f +
                            static_cast<float>(static_cast<int32_t>(n->sumY & 65535));
            const float denominator = static_cast<float>(static_cast<int32_t>(area));
            centroid.SetValue(slot * 2, x / denominator);
            centroid.SetValue(slot * 2 + 1, y / denominator);
        } else {
            centroid.ReinterpretCast<uint32_t>().SetValue(slot * 2, 0x7fc00000U);
            centroid.ReinterpretCast<uint32_t>().SetValue(slot * 2 + 1, 0x7fc00000U);
        }
    }
    __aicore__ inline void Flush(uint32_t first, uint32_t count)
    {
        Store(stats[first * 5], stat, count * 5);
        Store(centroids[first * 2], centroid, count * 2);
    }
    __aicore__ inline void Components()
    {
        if (!core) {
            Stage(nodes, 0);
            Flush(0, 1);
        }
        uint32_t label = Header(core)[1], first = label, staged = 0;
        for (uint32_t t = firstTile; t < lastTile; t += tileStep) {
            for (uint32_t j = 1; j <= meta[t * 16]; ++j) {
                const uint32_t id = t * stride + j;
                if (parents[id] != id)
                    continue;
                nodes[id].label = label++;
                Stage(nodes + id, staged++);
                if (staged == BATCH) {
                    Flush(first, staged);
                    staged = 0;
                    first = label;
                }
            }
        }
        if (staged)
            Flush(first, staged);
    }
    __aicore__ inline void RenderPairs(uint32_t tile)
    {
        auto source = denseBytes.ReinterpretCast<uint32_t>();
        auto mapped = denseBytes[8192].ReinterpretCast<uint32_t>();
        DataCopyExtParams p{1, RUN_WORDS * 4, 0, 0, 0};
        DataCopyPadExtParams<uint32_t> pad{false, 0, 0, 0};
        DataCopyPad(source, pairLabelsGm[tile * RUN_WORDS], p, pad);
        DataCopyExtParams mp{1, TILE_H * 8, 0, 0, 0};
        DataCopyPadExtParams<uint64_t> mpad{false, 0, 0, 0};
        DataCopyPad(masks, savedMasks[tile * TILE_H], mp, mpad);
        // Publish the scalar parent map and wait for both matrix/mask loads.
        Fence<HardEvent::S_V>();
        Fence<HardEvent::MTE2_V>();
        Muls(pixels.ReinterpretCast<int32_t>(), source.ReinterpretCast<int32_t>(), static_cast<int32_t>(4), RUN_WORDS);
        PipeBarrier<PIPE_V>();
        Gather(mapped, localParents, pixels, 0, RUN_WORDS);
        PipeBarrier<PIPE_V>();
        Gather(pixels, mapped, offsets.ReinterpretCast<uint32_t>(), 0, TILE_W * TILE_H);
        PipeBarrier<PIPE_V>();
        Select(pixels.ReinterpretCast<float>(), masks.ReinterpretCast<uint8_t>(), pixels.ReinterpretCast<float>(), 0.0f,
               SELMODE::VSEL_TENSOR_SCALAR_MODE, TILE_W * TILE_H);
        Fence<HardEvent::V_S>();
        StorePixels();
    }
    __aicore__ inline void Render()
    {
        // ClearTail and Components reuse this arena. Rebuild offsets here.
        if (UsePairMatrix()) {
            for (uint32_t y = 0; y < TILE_H; ++y)
                for (uint32_t x = 0; x < TILE_W; ++x)
                    offsets.SetValue(y * TILE_W + x, (y / 2 * TILE_W + x) * sizeof(uint32_t));
        }
        for (uint32_t t = firstTile; t < lastTile; t += tileStep) {
            ox = t % cols * TILE_W;
            oy = t / cols * TILE_H;
            tw = Min(TILE_W, W - ox);
            th = Min(TILE_H, H - oy);
            const uint32_t count = meta[t * 16], base = t * stride;
            parentData[0] = 0;
            for (uint32_t j = 1; j <= count; ++j)
                parentData[j] = nodes[parents[base + j]].label;
            if (UsePairMatrix()) {
                RenderPairs(t);
                continue;
            }
            // Define all padding before vector remap. Global IDs fit signed
            // int32; background clamps to map[0], foreground indexes 1..count.
            Fence<HardEvent::S_V>();
            Duplicate(pixels.ReinterpretCast<int32_t>(), static_cast<int32_t>(0), TILE_W * TILE_H);
            Fence<HardEvent::V_MTE2>();
            DataCopyExtParams p{static_cast<uint16_t>(th), tw * 4, (W - tw) * 4, (256 - (tw * 4 + 31) / 32 * 32) / 32,
                                0};
            DataCopyPadExtParams<int32_t> pad{true, 0, static_cast<uint8_t>((8 - tw % 8) % 8), 0};
            DataCopyPad(pixels.ReinterpretCast<int32_t>(), labels[oy * W + ox], p, pad);
            Fence<HardEvent::MTE2_V>();
            Adds(offsets, pixels.ReinterpretCast<int32_t>(), -static_cast<int32_t>(base), TILE_W * TILE_H);
            PipeBarrier<PIPE_V>();
            Maxs(offsets, offsets, static_cast<int32_t>(0), TILE_W * TILE_H);
            PipeBarrier<PIPE_V>();
            Muls(offsets, offsets, static_cast<int32_t>(sizeof(uint32_t)), TILE_W * TILE_H);
            PipeBarrier<PIPE_V>();
            Gather(pixels, localParents, offsets.ReinterpretCast<uint32_t>(), 0, TILE_W * TILE_H);
            Fence<HardEvent::V_S>();
            StorePixels();
        }
    }

public:
    __aicore__ inline void Init(GlobalTensor<uint8_t> x, GlobalTensor<int32_t> n, GlobalTensor<int32_t> l,
                                GlobalTensor<int32_t> s, GlobalTensor<float> c, GM_ADDR ws, uint32_t height,
                                uint32_t width, uint32_t cap, LocalTensor<uint8_t> arena, LocalTensor<uint8_t> second,
                                bool cyclic = false)
    {
        image = x;
        number = n;
        labels = l;
        stats = s;
        centroids = c;
        control = ws;
        H = height;
        W = width;
        capacity = cap;
        core = GetBlockIdx();
        cores = GetBlockNum();
        cols = (W + TILE_W - 1) / TILE_W;
        rows = (H + TILE_H - 1) / TILE_H;
        tiles = rows * cols;
        stride = ((TILE_W * TILE_H / (conn == 4 ? 2 : 4) + 1 + 15) / 16) * 16;
        tileStep = cyclic ? cores : 1;
        firstTile = cyclic ? core : static_cast<uint64_t>(tiles) * core / cores;
        lastTile = cyclic ? tiles : static_cast<uint64_t>(tiles) * (core + 1) / cores;
        meta = reinterpret_cast<__gm__ uint32_t*>(ws + CC_CONTROL_BYTES);
        nodes = reinterpret_cast<__gm__ CcRunNode*>(ws + CC_CONTROL_BYTES + tiles * 64);
        parents = reinterpret_cast<__gm__ uint32_t*>(nodes + tiles * stride);
        if (UsePairMatrix()) {
            auto* runBase = parents + tiles * stride;
            pairLabelsGm.SetGlobalBuffer(runBase);
            auto* edgeBase = runBase + tiles * RUN_WORDS;
            boundaries.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(edgeBase));
            savedMasks.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(edgeBase + tiles * EDGE_WORDS));
        }
        nodeBytes.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(nodes));
        anchor.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(ws));
        localNodes = reinterpret_cast<__ubuf__ CcRunNode*>(arena.GetPhyAddr());
        localWords = arena.ReinterpretCast<uint64_t>();
        localParents = arena[41024].ReinterpretCast<uint32_t>();
        denseBytes = second;
        denseWords = denseBytes.ReinterpretCast<uint64_t>();
        tileInput = arena[45152];
        tileHalf = arena[47200].ReinterpretCast<half>();
        masks = arena[51296].ReinterpretCast<uint64_t>();
        pixels = arena[51552].ReinterpretCast<uint32_t>();
        localCounts = arena[59744].ReinterpretCast<uint32_t>();
        offsets = arena[59872].ReinterpretCast<int32_t>();
        stat = arena.ReinterpretCast<int32_t>();
        centroid = second.ReinterpretCast<float>();
        edgeA = second.ReinterpretCast<int32_t>();
        edgeB = second[16384].ReinterpretCast<int32_t>();
        parentData = reinterpret_cast<__ubuf__ uint32_t*>(localParents.GetPhyAddr());
        countData = reinterpret_cast<__ubuf__ uint32_t*>(localCounts.GetPhyAddr());
        maskData = reinterpret_cast<__ubuf__ uint64_t*>(masks.GetPhyAddr());
        pixelData = reinterpret_cast<__ubuf__ uint32_t*>(pixels.GetPhyAddr());
        localData = reinterpret_cast<__ubuf__ uint64_t*>(localWords.GetPhyAddr());
        denseData = reinterpret_cast<__ubuf__ uint64_t*>(denseWords.GetPhyAddr());
        edgeDataA = reinterpret_cast<__ubuf__ int32_t*>(edgeA.GetPhyAddr());
        edgeDataB = reinterpret_cast<__ubuf__ int32_t*>(edgeB.GetPhyAddr());

        if (conn == 8 && !UsePairMatrix() && firstTile < lastTile) {
            for (uint32_t y = 0; y < TILE_H; ++y)
                for (uint32_t x = 0; x < TILE_W; ++x)
                    offsets.SetValue(y * TILE_W + x, (y / 2 * TILE_W + x) * sizeof(uint32_t));
        }
    }
    __aicore__ inline void Process()
    {
        for (uint32_t t = firstTile; t < lastTile; t += tileStep) {
            LoadTile(t);
            LabelLocal();
            CommitTile(t);
        }
        Barrier();
        MergeTiles();
        CountRoots();
        Barrier();
        Prefix();
        Barrier();
        ClearTail();
        Components();
        Barrier();
        Render();
    }
};
} // namespace CcStats
#endif
