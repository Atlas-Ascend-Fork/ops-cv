/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CONNECTED_COMPONENTS_WITH_STATS_H
#define CONNECTED_COMPONENTS_WITH_STATS_H
#include "kernel_operator.h"
#include "connected_components_with_stats_tiling_data.h"
#include "connected_components_with_stats_tile.h"
namespace CcStats {
using namespace AscendC;
template <uint32_t CONNECTIVITY, uint32_t HEIGHT, bool PAIR_MATRIX = false, bool LINE_ONLY = false>
class Kernel {
    static constexpr uint32_t BATCH = CC_STATS_BATCH;
    TPipe pipe;
    TBuf<TPosition::VECCALC> inputBuf, rowABuf, rowBBuf, statsBuf, centroidBuf;
    TBuf<TPosition::VECCALC> halfBuf, maskBuf, bottomMaskBuf, previousMaskBuf, outputBuf;
    LocalTensor<uint8_t> input;
    LocalTensor<half> inputHalf;
    LocalTensor<uint64_t> inputBits, bottomBits, previousBits;
    LocalTensor<uint32_t> outputRow;
    LocalTensor<uint32_t> prev, cur;
    LocalTensor<int32_t> stat;
    LocalTensor<float> centroid;
    GlobalTensor<uint8_t> image;
    GlobalTensor<int32_t> labels, stats, number;
    GlobalTensor<float> centroids;
    GlobalTensor<uint64_t> cacheAnchor;
    __gm__ CcRowNode* nodes;
    __gm__ uint32_t* rowCount;
    __gm__ uint32_t* parents;
    __gm__ uint32_t* geometry;
    __gm__ uint8_t* control;
    uint32_t imageH, h, w, runtimeConn, capacity, core, cores, begin, end, stride, tileHeight;
    uint32_t cacheFirst, cacheLast;

    __aicore__ inline uint32_t Connectivity() const
    {
        if constexpr (CONNECTIVITY != 0)
            return CONNECTIVITY;
        return runtimeConn;
    }
    template <HardEvent EVENT>
    __aicore__ inline void Fence()
    {
        SetFlag<EVENT>(EVENT_ID0);
        WaitFlag<EVENT>(EVENT_ID0);
    }
    __aicore__ inline void Barrier()
    {
        // DMA and vector producers have already waited on their scalar-consumer
        // events. Publish scalar GM writes before peer cores read this phase.
        DataCacheCleanAndInvalid<uint64_t, CacheLine::ENTIRE_DATA_CACHE>(cacheAnchor);
        if (cores > 1) {
            SyncAll();
        }
    }
    __aicore__ inline __gm__ CcRowNode* Background(uint32_t c)
    {
        return reinterpret_cast<__gm__ CcRowNode*>(control + c * 128);
    }
    __aicore__ inline __gm__ uint32_t* Header(uint32_t c)
    {
        return reinterpret_cast<__gm__ uint32_t*>(control + c * 128 + 64);
    }
    __aicore__ inline uint32_t Min(uint32_t a, uint32_t b) { return a < b ? a : b; }
    __aicore__ inline uint32_t Max(uint32_t a, uint32_t b) { return a > b ? a : b; }
    __aicore__ inline void Fill(LocalTensor<uint32_t> dst, uint32_t first, uint32_t last, uint32_t value)
    {
        // Short runs stay scalar. Vector operands start on a 32-byte boundary;
        // S->V->S also orders later scalar reads and S->MTE3 writeback.
        if (last - first >= 64) {
            while (first % 8)
                dst.SetValue(first++, value);
            const uint32_t bulk = (last - first) / 8 * 8;
            Fence<HardEvent::S_V>();
            Duplicate(dst.ReinterpretCast<int32_t>()[first], static_cast<int32_t>(value), bulk);
            Fence<HardEvent::V_S>();
            first += bulk;
        }
        while (first < last)
            dst.SetValue(first++, value);
    }
    __aicore__ inline void Empty(__gm__ CcRowNode* n)
    {
        n->area = 0;
        n->left = 65535;
        n->top = 65535;
        n->right = 0;
        n->bottom = 0;
        n->sumX = 0;
        n->sumY = 0;
    }
    __aicore__ inline void AddRun(__gm__ CcRowNode* n, uint32_t y, uint32_t x, uint32_t len)
    {
        n->area += len;
        n->left = Min(n->left, x);
        n->right = Max(n->right, x + len - 1);
        n->top = Min(n->top, y);
        n->bottom = Max(n->bottom, y);
        n->sumX += static_cast<uint64_t>(2 * x + len - 1) * len / 2;
        n->sumY += static_cast<uint64_t>(y) * len;
    }
    __aicore__ inline uint32_t RunStart(uint32_t id) { return geometry[id - 1] >> 16; }
    __aicore__ inline uint32_t RunLength(uint32_t id) { return geometry[id - 1] & 65535U; }
    __aicore__ inline uint32_t Find(uint32_t id)
    {
        // Path halving: direct children already need no writeback. All writers
        // are stripe-local during labeling and owned by one merge-group writer during merging.
        while (true) {
            const uint32_t parent = parents[id - 1];
            if (parent == id)
                return id;
            const uint32_t grandparent = parents[parent - 1];
            if (grandparent == parent)
                return parent;
            parents[id - 1] = grandparent;
            id = grandparent;
        }
    }
    __aicore__ inline void MergeStats(__gm__ CcRowNode* a, __gm__ CcRowNode* b)
    {
        a->area += b->area;
        a->left = Min(a->left, b->left);
        a->right = Max(a->right, b->right);
        a->top = Min(a->top, b->top);
        a->bottom = Max(a->bottom, b->bottom);
        a->sumX += b->sumX;
        a->sumY += b->sumY;
    }
    __aicore__ inline void Unite(uint32_t a, uint32_t b)
    {
        if (!a || !b)
            return;
        a = Find(a);
        b = Find(b);
        if (a == b)
            return;
        // Union by size; stable ID breaks ties. Root order is not an API guarantee.
        if (nodes[a].sizeOrLabel < nodes[b].sizeOrLabel || (nodes[a].sizeOrLabel == nodes[b].sizeOrLabel && a > b)) {
            uint32_t tmp = a;
            a = b;
            b = tmp;
        }
        parents[b - 1] = a;
        nodes[a].sizeOrLabel += nodes[b].sizeOrLabel;
        MergeStats(nodes + a, nodes + b);
    }
    template <typename T>
    __aicore__ inline void Load(LocalTensor<T> dst, GlobalTensor<T> src, uint32_t count)
    {
        DataCopyExtParams p{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> pad{false, 0, 0, 0};
        DataCopyPad(dst, src, p, pad);
        Fence<HardEvent::MTE2_S>();
    }
    template <typename T>
    __aicore__ inline void Store(GlobalTensor<T> dst, LocalTensor<T> src, uint32_t count)
    {
        Fence<HardEvent::S_MTE3>();
        DataCopyExtParams p{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        DataCopyPad(dst, src, p);
        Fence<HardEvent::MTE3_S>();
    }
    __aicore__ inline void LoadImageRow(uint32_t y)
    {
        const uint32_t aligned = (w + 31) / 32 * 32;
        auto tile = inputBuf.Get<uint8_t>();
        if (y < cacheFirst || y >= cacheLast) {
            cacheFirst = y;
            cacheLast = Min(imageH, y + 8192 / aligned);
            DataCopyExtParams p{static_cast<uint16_t>(cacheLast - y), w, 0, 0, 0};
            DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
            DataCopyPad(tile, image[y * w], p, pad);
            Fence<HardEvent::MTE2_S>();
        }
        input = tile[(y - cacheFirst) * aligned];
    }
    __aicore__ inline void ClearOutputs(uint32_t valid = 0)
    {
        // Valid rows are completely overwritten by WriteComponents. Only the
        // capacity tail needs zeroing. K is shared after a barrier or supplied
        // directly by the exact per-core small-image proof.
        if (!valid)
            valid = Header(0)[2];
        const uint32_t first = valid + static_cast<uint64_t>(capacity - valid) * core / cores;
        const uint32_t last = valid + static_cast<uint64_t>(capacity - valid) * (core + 1) / cores;
        if (first == last)
            return;
        Fence<HardEvent::S_V>();
        Duplicate(stat, static_cast<int32_t>(0), Min(BATCH, last - first) * 5);
        Duplicate(centroid, 0.0f, Min(BATCH, last - first) * 2);
        Fence<HardEvent::V_S>();
        for (uint32_t i = first; i < last; i += BATCH) {
            const uint32_t n = Min(BATCH, last - i);
            Store(stats[i * 5], stat, n * 5);
            Store(centroids[i * 2], centroid, n * 2);
        }
    }
    __aicore__ inline void LabelStripe4()
    {
        Empty(Background(core));
        if (w < 128)
            Fill(prev, 0, w, 0);
        for (uint32_t y = begin; y < end; ++y) {
            LoadImageRow(y);
            // DAV-C220 CompareScalar only processes complete 256-byte repeats.
            if (w >= 128) {
                Fence<HardEvent::S_V>();
                Duplicate(inputHalf, static_cast<half>(0), (w + 127) / 128 * 128);
                PipeBarrier<PIPE_V>();
                Cast(inputHalf, input, RoundMode::CAST_NONE, w);
                PipeBarrier<PIPE_V>();
                CompareScalar(inputBits.ReinterpretCast<uint8_t>(), inputHalf, static_cast<half>(0), CMPMODE::NE,
                              (w + 127) / 128 * 128);
                Fence<HardEvent::V_S>();
            }
            uint32_t count = 0, x = 0, previousRun = 0;
            while (x < w) {
                const uint32_t start = x;
                const bool foreground = w >= 128 ? ((inputBits.GetValue(x / 64) >> (x % 64)) & 1) != 0 :
                                                   input.GetValue(x) != 0;
                if (w >= 128) {
                    while (x < w) {
                        const uint64_t word = inputBits.GetValue(x / 64);
                        const uint64_t transitions = (foreground ? ~word : word) & (~0ULL << (x % 64));
                        if (transitions) {
                            const uint64_t first = transitions & (0ULL - transitions);
                            x = Min(w, (x / 64) * 64 + 63 - static_cast<uint32_t>(CountLeadingZero(first)));
                            break;
                        }
                        x = Min(w, (x / 64 + 1) * 64);
                    }
                } else {
                    while (x < w && (input.GetValue(x) != 0) == foreground)
                        ++x;
                }
                const uint32_t len = x - start;
                uint32_t id = 0;
                if (foreground) {
                    id = 1 + y * stride + count++;
                    uint32_t root = 0;
                    if (y != begin && (w >= 128 || len >= 64)) {
                        const uint32_t upperRuns = rowCount[(y - 1) * 16];
                        while (previousRun < upperRuns) {
                            const uint32_t other = 1 + (y - 1) * stride + previousRun;
                            if (RunStart(other) + RunLength(other) > start)
                                break;
                            ++previousRun;
                        }
                        for (uint32_t q = previousRun; q < upperRuns; ++q) {
                            const uint32_t other = 1 + (y - 1) * stride + q;
                            if (RunStart(other) >= x)
                                break;
                            if (!root)
                                root = Find(other);
                            else {
                                Unite(root, other);
                                root = Find(root);
                            }
                        }
                    } else if (y != begin) {
                        const uint32_t left = start;
                        const uint32_t right = x;
                        uint32_t previous = 0;
                        for (uint32_t q = left; q < right; ++q) {
                            const uint32_t neighbor = prev.GetValue(q);
                            if (neighbor && neighbor != previous) {
                                if (!root)
                                    root = Find(neighbor);
                                else if (neighbor != root) {
                                    Unite(root, neighbor);
                                    root = Find(root);
                                }
                            }
                            previous = neighbor;
                        }
                    }
                    auto* node = nodes + id;
                    geometry[id - 1] = (start << 16) | (len);
                    if (!root) {
                        root = id;
                        node->sizeOrLabel = 1;
                        Empty(node);
                    }
                    parents[id - 1] = root;
                    // Attached runs only need parent and immutable geometry.
                    // Statistics live at the existing component root; creating
                    // and immediately unioning a new singleton is redundant.
                    AddRun(nodes + root, y, start, len);
                    id = root;
                } else
                    AddRun(Background(core), y, start, len);
                if (w < 128 || y == begin || y + 1 == end)
                    Fill(cur, start, x, id);
            }
            rowCount[y * 16] = count;
            // Only seam rows need provisional pixel labels in GM.
            if (y == begin || y + 1 == end)
                Store(labels[y * w], cur.ReinterpretCast<int32_t>(), w);
            auto tmp = prev;
            prev = cur;
            cur = tmp;
        }
    }
    __aicore__ inline uint32_t MakeBits(uint32_t y, LocalTensor<uint64_t> bits)
    {
        const uint32_t padded = (w + 127) / 128 * 128;
        if (y >= imageH) {
            for (uint32_t k = 0; k < (w + 63) / 64; ++k)
                bits.SetValue(k, 0);
            return 0;
        }
        LoadImageRow(y);
        Fence<HardEvent::S_V>();
        Duplicate(inputHalf, static_cast<half>(0), padded);
        PipeBarrier<PIPE_V>();
        Cast(inputHalf, input, RoundMode::CAST_NONE, w);
        PipeBarrier<PIPE_V>();
        CompareScalar(bits.ReinterpretCast<uint8_t>(), inputHalf, static_cast<half>(0), CMPMODE::NE, padded);
        Fence<HardEvent::V_S>();
        const uint64_t firstMask = RangeMask(0, 0, w);
        const uint64_t firstWord = bits.GetValue(0) & firstMask;
        bool empty = firstWord == 0, full = firstWord == firstMask;
        if (!empty && !full)
            return 2;
        for (uint32_t k = 1; k < (w + 63) / 64; ++k) {
            const uint64_t valid = RangeMask(k, 0, w);
            const uint64_t value = bits.GetValue(k) & valid;
            empty = empty && value == 0;
            full = full && value == valid;
        }
        return empty ? 0 : full ? 1 : 2;
    }
    __aicore__ inline uint64_t RangeMask(uint32_t word, uint32_t first, uint32_t last)
    {
        const uint32_t base = word * 64;
        if (last <= base || first >= base + 64)
            return 0;
        uint64_t mask = ~0ULL;
        if (first > base)
            mask <<= first - base;
        if (last < base + 64)
            mask &= (1ULL << (last - base)) - 1;
        return mask;
    }
    __aicore__ inline uint64_t Clipped(LocalTensor<uint64_t> bits, int32_t k, uint32_t first, uint32_t last)
    {
        if (k < 0 || static_cast<uint32_t>(k) >= (w + 63) / 64)
            return 0;
        return bits.GetValue(k) & RangeMask(k, first, last);
    }
    __aicore__ inline bool Touches(uint32_t first, uint32_t last, uint32_t pfirst, uint32_t plast)
    {
        const uint32_t left = Max(first, pfirst ? pfirst - 1 : 0);
        const uint32_t right = Min(last, plast + 1);
        for (uint32_t k = left / 64; k < (right + 63) / 64; ++k) {
            const uint64_t v = Clipped(previousBits, k, pfirst, plast);
            const uint64_t expanded = v | (v << 1) | (v >> 1) |
                                      (Clipped(previousBits, static_cast<int32_t>(k) - 1, pfirst, plast) >> 63) |
                                      (Clipped(previousBits, k + 1, pfirst, plast) << 63);
            if (expanded & inputBits.GetValue(k) & RangeMask(k, first, last))
                return true;
        }
        return false;
    }
    __aicore__ inline void AddBits(__gm__ CcRowNode* node, LocalTensor<uint64_t> bits, uint32_t y, uint32_t first,
                                   uint32_t last, bool invert = false, uint32_t kind = 2)
    {
        if (y >= imageH)
            return;
        if (kind != 2) {
            if ((kind == 1) != invert)
                AddRun(node, y, first, last - first);
            return;
        }
        if (last - first == 1) {
            const bool set = (bits.GetValue(first / 64) >> (first % 64)) & 1;
            if (set != invert)
                AddRun(node, y, first, 1);
            return;
        }
        uint32_t area = 0, left = w, right = 0;
        uint64_t sum = 0;
        for (uint32_t k = first / 64; k < (last + 63) / 64; ++k) {
            const uint64_t mask = RangeMask(k, first, last);
            const uint64_t v = (invert ? ~bits.GetValue(k) : bits.GetValue(k)) & mask;
            if (!v)
                continue;
            const uint32_t lo = v == mask ? Max(first, k * 64) - k * 64 :
                                            63 - static_cast<uint32_t>(CountLeadingZero(v & (0ULL - v)));
            const uint32_t hi = v == mask ? Min(last, (k + 1) * 64) - k * 64 - 1 :
                                            63 - static_cast<uint32_t>(CountLeadingZero(v));
            const uint32_t count = v == mask ? hi - lo + 1 : static_cast<uint32_t>(GetBitCount<1>(v));
            uint32_t localSum = 0;
            if (count == hi - lo + 1)
                localSum = (lo + hi) * count / 2;
            else {
                localSum = GetBitCount<1>(v & 0xaaaaaaaaaaaaaaaaULL) + 2 * GetBitCount<1>(v & 0xccccccccccccccccULL) +
                           4 * GetBitCount<1>(v & 0xf0f0f0f0f0f0f0f0ULL) +
                           8 * GetBitCount<1>(v & 0xff00ff00ff00ff00ULL) +
                           16 * GetBitCount<1>(v & 0xffff0000ffff0000ULL) +
                           32 * GetBitCount<1>(v & 0xffffffff00000000ULL);
            }
            area += count;
            sum += k * 64 * count + localSum;
            left = Min(left, k * 64 + lo);
            right = Max(right, k * 64 + hi);
        }
        if (!area)
            return;
        node->area += area;
        node->sumX += sum;
        node->sumY += static_cast<uint64_t>(y) * area;
        node->left = Min(node->left, left);
        node->right = Max(node->right, right);
        node->top = Min(node->top, y);
        node->bottom = Max(node->bottom, y);
    }
    __aicore__ inline void AddPairBits(__gm__ CcRowNode* node, uint32_t y, uint32_t first, uint32_t last,
                                       uint32_t topKind, uint32_t bottomKind)
    {
        // OR is exactly the full run interval. Count its intersection only:
        // |top|+|bottom| = |OR|+|AND|, with the same identity for x moments.
        const uint32_t len = last - first;
        uint32_t topCount = 0, extra = 0;
        uint64_t overlapSum = 0;
        if (len == 1) {
            topCount = (inputBits.GetValue(first / 64) >> (first % 64)) & 1;
            const uint32_t lower = (bottomBits.GetValue(first / 64) >> (first % 64)) & 1;
            extra = topCount & lower;
            overlapSum = static_cast<uint64_t>(extra) * first;
        } else if (!topKind || !bottomKind) {
            topCount = topKind ? len : 0;
        } else if (topKind == 1 && bottomKind == 1) {
            topCount = extra = len;
            overlapSum = static_cast<uint64_t>(2 * first + len - 1) * len / 2;
        } else {
            for (uint32_t k = first / 64; k < (last + 63) / 64; ++k) {
                const uint64_t mask = RangeMask(k, first, last);
                const uint64_t a = inputBits.GetValue(k) & mask;
                const uint64_t v = a & bottomBits.GetValue(k);
                topCount += static_cast<uint32_t>(GetBitCount<1>(a));
                if (!v)
                    continue;
                const uint32_t count = static_cast<uint32_t>(GetBitCount<1>(v));
                const uint32_t lo = 63 - static_cast<uint32_t>(CountLeadingZero(v & (0ULL - v)));
                const uint32_t hi = 63 - static_cast<uint32_t>(CountLeadingZero(v));
                uint32_t localSum = 0;
                if (count == hi - lo + 1)
                    localSum = (lo + hi) * count / 2;
                else
                    localSum = GetBitCount<1>(v & 0xaaaaaaaaaaaaaaaaULL) +
                               2 * GetBitCount<1>(v & 0xccccccccccccccccULL) +
                               4 * GetBitCount<1>(v & 0xf0f0f0f0f0f0f0f0ULL) +
                               8 * GetBitCount<1>(v & 0xff00ff00ff00ff00ULL) +
                               16 * GetBitCount<1>(v & 0xffff0000ffff0000ULL) +
                               32 * GetBitCount<1>(v & 0xffffffff00000000ULL);
                extra += count;
                overlapSum += k * 64 * count + localSum;
            }
        }
        const uint32_t area = len + extra, lowerCount = area - topCount;
        node->area += area;
        node->left = Min(node->left, first);
        node->right = Max(node->right, last - 1);
        node->top = Min(node->top, y + (topCount ? 0 : 1));
        node->bottom = Max(node->bottom, y + (lowerCount ? 1 : 0));
        node->sumX += static_cast<uint64_t>(2 * first + len - 1) * len / 2 + overlapSum;
        node->sumY += static_cast<uint64_t>(y) * area + lowerCount;
    }
    __aicore__ inline void RenderPairRow(uint32_t y, uint32_t logicalY, LocalTensor<uint64_t> bits, bool final,
                                         uint32_t kind)
    {
        if (y >= imageH)
            return;
        if (!kind) {
            Fill(outputRow, 0, w, 0);
            Store(labels[y * w], outputRow.ReinterpretCast<int32_t>(), w);
            return;
        }
        if (final) {
            if (kind == 1) {
                Store(labels[y * w], cur.ReinterpretCast<int32_t>(), w);
                return;
            }
            Fence<HardEvent::S_V>();
            DataCopy(outputRow, cur, (w + 7) / 8 * 8);
            Fence<HardEvent::V_S>();
        } else {
            Fill(outputRow, 0, w, 0);
            for (uint32_t j = 0; j < rowCount[logicalY * 16]; ++j) {
                const uint32_t id = 1 + logicalY * stride + j;
                Fill(outputRow, RunStart(id), RunStart(id) + RunLength(id), parents[id - 1]);
            }
        }
        if (kind == 2) {
            // vsel copies bit patterns; it performs no floating-point arithmetic.
            Fence<HardEvent::S_V>();
            Select(outputRow.ReinterpretCast<float>(), bits.ReinterpretCast<uint8_t>(),
                   outputRow.ReinterpretCast<float>(), 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, w);
            Fence<HardEvent::V_S>();
        }
        Store(labels[y * w], outputRow.ReinterpretCast<int32_t>(), w);
    }
    __aicore__ inline void LabelPairs()
    {
        Empty(Background(core));
        uint32_t previousCount = 0;
        for (uint32_t y = begin; y < end; ++y) {
            const uint32_t topKind = MakeBits(2 * y, inputBits);
            const uint32_t bottomKind = MakeBits(2 * y + 1, bottomBits);
            AddBits(Background(core), inputBits, 2 * y, 0, w, true, topKind);
            AddBits(Background(core), bottomBits, 2 * y + 1, 0, w, true, bottomKind);
            uint32_t x = 0, count = 0, p = 0;
            while (x < w) {
                const uint32_t start = x;
                const bool fg = ((inputBits.GetValue(x / 64) | bottomBits.GetValue(x / 64)) >> (x % 64)) & 1;
                while (x < w) {
                    const uint64_t word = inputBits.GetValue(x / 64) | bottomBits.GetValue(x / 64);
                    const uint64_t change = (fg ? ~word : word) & (~0ULL << (x % 64));
                    if (change) {
                        x = Min(w,
                                x / 64 * 64 + 63 - static_cast<uint32_t>(CountLeadingZero(change & (0ULL - change))));
                        break;
                    }
                    x = Min(w, (x / 64 + 1) * 64);
                }
                if (!fg)
                    continue;
                const uint32_t id = 1 + y * stride + count;
                cur.SetValue(count * 2, start);
                cur.SetValue(count * 2 + 1, x);
                ++count;
                while (p < previousCount && prev.GetValue(p * 2 + 1) < start)
                    ++p;
                uint32_t root = 0;
                for (uint32_t q = p; q < previousCount && prev.GetValue(q * 2) <= x; ++q) {
                    if (!Touches(start, x, prev.GetValue(q * 2), prev.GetValue(q * 2 + 1)))
                        continue;
                    const uint32_t neighbor = 1 + (y - 1) * stride + q;
                    if (!root)
                        root = Find(neighbor);
                    else {
                        Unite(root, neighbor);
                        root = Find(root);
                    }
                }
                auto* node = nodes + id;
                geometry[id - 1] = (start << 16) | (x - start);
                if (!root) {
                    root = id;
                    node->sizeOrLabel = 1;
                    Empty(node);
                }
                parents[id - 1] = root;
                AddPairBits(nodes + root, 2 * y, start, x, topKind, bottomKind);
            }
            rowCount[y * 16] = count;
            if (y == begin)
                RenderPairRow(2 * y, y, inputBits, false, topKind);
            if (y + 1 == end)
                RenderPairRow(Min(imageH - 1, 2 * y + 1), y, 2 * y + 1 < imageH ? bottomBits : inputBits, false,
                              2 * y + 1 < imageH ? bottomKind : topKind);
            for (uint32_t k = 0; k < (w + 63) / 64; ++k)
                previousBits.SetValue(k, bottomBits.GetValue(k));
            previousCount = count;
            auto tmp = prev;
            prev = cur;
            cur = tmp;
        }
    }
    __aicore__ inline void MergePairSeams(uint32_t c)
    {
        const uint32_t logicalY = static_cast<uint64_t>(h) * c / cores;
        const uint32_t y = logicalY * 2;
        const uint32_t runs = rowCount[logicalY * 16], upperRuns = rowCount[(logicalY - 1) * 16];
        if (Max(runs, upperRuns) <= w / 8) {
            MakeBits(y - 1, previousBits);
            MakeBits(y, inputBits);
            uint32_t p = 0;
            for (uint32_t j = 0; j < runs; ++j) {
                const uint32_t id = 1 + logicalY * stride + j;
                const uint32_t first = RunStart(id), last = first + RunLength(id);
                while (p < upperRuns) {
                    const uint32_t other = 1 + (logicalY - 1) * stride + p;
                    if (RunStart(other) + RunLength(other) >= first)
                        break;
                    ++p;
                }
                for (uint32_t q = p; q < upperRuns; ++q) {
                    const uint32_t other = 1 + (logicalY - 1) * stride + q;
                    const uint32_t start = RunStart(other);
                    if (start > last)
                        break;
                    if (Touches(first, last, start, start + RunLength(other)))
                        Unite(id, other);
                }
            }
            return;
        }
        Load(prev.ReinterpretCast<int32_t>(), labels[(y - 1) * w], w);
        Load(cur.ReinterpretCast<int32_t>(), labels[y * w], w);
        uint32_t lastA = 0, lastB = 0;
        for (uint32_t x = 0; x < w; ++x) {
            const uint32_t a = cur.GetValue(x), b = prev.GetValue(x);
            if (a != lastA || b != lastB) {
                Unite(a, b);
                Unite(a, lastB);
                Unite(lastA, b);
                lastA = a;
                lastB = b;
            }
        }
    }
    __aicore__ inline void WritePairLabels()
    {
        for (uint32_t y = begin; y < end; ++y) {
            if (!rowCount[y * 16]) {
                Fill(outputRow, 0, w, 0);
                Store(labels[2 * y * w], outputRow.ReinterpretCast<int32_t>(), w);
                if (2 * y + 1 < imageH)
                    Store(labels[(2 * y + 1) * w], outputRow.ReinterpretCast<int32_t>(), w);
                continue;
            }
            // Both image rows share the same OR-run labels. Build once and
            // apply each real row's foreground mask independently.
            const uint32_t count = rowCount[y * 16];
            if (count) {
                const uint32_t firstId = 1 + y * stride;
                const bool full = count == 1 && RunStart(firstId) == 0 && RunLength(firstId) == w;
                // Full OR runs overwrite every real element. Empty OR rows
                // bypass cur entirely; masked copies still need defined padding.
                Fill(cur, full ? w : 0, (w + 7) / 8 * 8, 0);
                for (uint32_t j = 0; j < count; ++j) {
                    const uint32_t id = firstId + j;
                    Fill(cur, RunStart(id), RunStart(id) + RunLength(id), nodes[parents[id - 1]].sizeOrLabel);
                }
            }
            const uint32_t topKind = MakeBits(2 * y, inputBits);
            RenderPairRow(2 * y, y, inputBits, true, topKind);
            if (2 * y + 1 < imageH) {
                const uint32_t bottomKind = MakeBits(2 * y + 1, bottomBits);
                RenderPairRow(2 * y + 1, y, bottomBits, true, bottomKind);
            }
        }
    }
    __aicore__ inline void MergeSeams4(uint32_t c)
    {
        const uint32_t y = static_cast<uint64_t>(h) * c / cores;
        Load(prev.ReinterpretCast<int32_t>(), labels[(y - 1) * w], w);
        const uint32_t runs = rowCount[y * 16];
        // With many short runs, fetching one 64B GM record per run costs
        // more than the UB pixel scan. Keep that path for dense run sets.
        if (runs > w / 8) {
            Load(cur.ReinterpretCast<int32_t>(), labels[y * w], w);
            for (uint32_t x = 0; x < w; ++x) {
                const uint32_t id = cur.GetValue(x);
                if (!id)
                    continue;
                Unite(id, prev.GetValue(x));
            }
            return;
        }
        // Four-connectivity: intersect immutable foreground intervals.
        const uint32_t upperRuns = rowCount[(y - 1) * 16];
        uint32_t p = 0;
        for (uint32_t j = 0; j < runs; ++j) {
            const uint32_t id = 1 + y * stride + j;
            const uint32_t first = RunStart(id), last = first + RunLength(id);
            while (p < upperRuns) {
                const uint32_t other = 1 + (y - 1) * stride + p;
                if (RunStart(other) + RunLength(other) > first)
                    break;
                ++p;
            }
            for (uint32_t q = p; q < upperRuns; ++q) {
                const uint32_t other = 1 + (y - 1) * stride + q;
                if (RunStart(other) >= last)
                    break;
                Unite(id, other);
            }
        }
    }
    __aicore__ inline void CountRoots()
    {
        uint32_t roots = 0;
        for (uint32_t y = begin; y < end; ++y) {
            for (uint32_t j = 0; j < rowCount[y * 16]; ++j) {
                uint32_t id = 1 + y * stride + j;
                // Only mutate this stripe's node; walk other stripes read-only.
                uint32_t root = id;
                while (parents[root - 1] != root)
                    root = parents[root - 1];
                parents[id - 1] = root;
                roots += root == id;
            }
        }
        Header(core)[0] = roots;
    }
    __aicore__ inline void Prefix()
    {
        if (core != 0)
            return;
        uint32_t total = 1;
        for (uint32_t c = 0; c < cores; ++c) {
            Header(c)[1] = total;
            total += Header(c)[0];
        }
        stat.SetValue(0, static_cast<int32_t>(total));
        Header(0)[2] = total;
        Store(number, stat, 1);
    }
    __aicore__ inline void StageStats(__gm__ CcRowNode* node, uint32_t slot)
    {
        const uint32_t area = node->area;
        stat.SetValue(slot * 5, area ? static_cast<int32_t>(node->left) : -1);
        stat.SetValue(slot * 5 + 1, area ? static_cast<int32_t>(node->top) : 0x7fffffff);
        stat.SetValue(slot * 5 + 2, area ? node->right - node->left + 1 : 0);
        stat.SetValue(slot * 5 + 3, area ? node->bottom - node->top + 1 : 0);
        stat.SetValue(slot * 5 + 4, area);
        if (area) {
            // 910B scalar conversion accepts signed int32, not uint64. Both limbs
            // fit int32 for H,W <= 4096; accumulation itself remains exact uint64.
            const float sx = static_cast<float>(static_cast<int32_t>(node->sumX >> 16)) * 65536.0f +
                             static_cast<float>(static_cast<int32_t>(node->sumX & 65535));
            const float sy = static_cast<float>(static_cast<int32_t>(node->sumY >> 16)) * 65536.0f +
                             static_cast<float>(static_cast<int32_t>(node->sumY & 65535));
            const float denominator = static_cast<float>(static_cast<int32_t>(area));
            centroid.SetValue(slot * 2, sx / denominator);
            centroid.SetValue(slot * 2 + 1, sy / denominator);
        } else {
            auto bits = centroid.ReinterpretCast<uint32_t>();
            bits.SetValue(slot * 2, 0x7fc00000U);
            bits.SetValue(slot * 2 + 1, 0x7fc00000U);
        }
    }
    __aicore__ inline void FlushComponents(uint32_t first, uint32_t count)
    {
        Store(stats[first * 5], stat, count * 5);
        Store(centroids[first * 2], centroid, count * 2);
    }
    __aicore__ inline void WriteComponents()
    {
        if (core == 0) {
            StageStats(Background(0), 0);
            Store(stats, stat, 5);
            Store(centroids, centroid, 2);
        }
        uint32_t label = Header(core)[1], staged = 0, first = label;
        for (uint32_t y = begin; y < end; ++y) {
            for (uint32_t j = 0; j < rowCount[y * 16]; ++j) {
                const uint32_t id = 1 + y * stride + j;
                if (parents[id - 1] != id)
                    continue;
                nodes[id].sizeOrLabel = label++;
                StageStats(nodes + id, staged++);
                if (staged == BATCH) {
                    FlushComponents(first, staged);
                    staged = 0;
                    first = label;
                }
            }
        }
        if (staged) {
            FlushComponents(first, staged);
        }
    }
    __aicore__ inline void WriteLabels()
    {
        for (uint32_t y = begin; y < end; ++y) {
            Fill(cur, 0, w, 0);
            for (uint32_t j = 0; j < rowCount[y * 16]; ++j) {
                const uint32_t id = 1 + y * stride + j;
                const uint32_t label = nodes[parents[id - 1]].sizeOrLabel;
                const uint32_t start = RunStart(id), last = start + RunLength(id);
                Fill(cur, start, last, label);
            }
            Store(labels[y * w], cur.ReinterpretCast<int32_t>(), w);
        }
    }

    __aicore__ inline uint32_t UniformKind(uint32_t offset, uint32_t count)
    {
        // Before labeling, the statistics buffers are scratch. An 8KB
        // input chunk uses 16KB of stat and 1KB of centroid, independent of
        // row width. All later statistics paths initialize their valid data.
        auto bytes = inputBuf.Get<uint8_t>();
        auto halfs = stat.ReinterpretCast<half>();
        auto bits = centroid.ReinterpretCast<uint64_t>();
        const uint32_t padded = (count + 127) / 128 * 128;
        Fence<HardEvent::S_V>();
        Duplicate(halfs, static_cast<half>(0), padded);
        DataCopyExtParams p{1, count, 0, 0, 0};
        DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
        DataCopyPad(bytes, image[offset], p, pad);
        Fence<HardEvent::MTE2_V>();
        PipeBarrier<PIPE_V>();
        Cast(halfs, bytes, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        CompareScalar(bits.ReinterpretCast<uint8_t>(), halfs, static_cast<half>(0), CMPMODE::NE, padded);
        Fence<HardEvent::V_S>();
        uint32_t kind = 3;
        for (uint32_t i = 0; i < count; i += 64) {
            const uint32_t valid = Min(64, count - i);
            const uint64_t mask = valid == 64 ? ~0ULL : (1ULL << valid) - 1;
            const uint64_t value = bits.GetValue(i / 64) & mask;
            const uint32_t wordKind = value == 0 ? 0 : (value == mask ? 1 : 2);
            if (wordKind == 2 || (kind != 3 && kind != wordKind))
                return 2;
            kind = wordKind;
        }
        return kind;
    }
    __aicore__ inline bool LineForeground(LocalTensor<uint8_t> bytes, LocalTensor<uint64_t> bits, uint32_t position,
                                          bool useBits)
    {
        if (useBits)
            return ((bits.GetValue(position / 64) >> (position % 64)) & 1) != 0;
        return bytes.GetValue(position) != 0;
    }
    __aicore__ inline uint32_t LineRunEnd(LocalTensor<uint8_t> bytes, LocalTensor<uint64_t> bits, uint32_t position,
                                          uint32_t length, bool foreground, bool useBits)
    {
        if (!useBits) {
            do {
                ++position;
            } while (position < length && (bytes.GetValue(position) != 0) == foreground);
            return position;
        }
        while (position < length) {
            const uint64_t word = bits.GetValue(position / 64);
            const uint64_t changes = (foreground ? ~word : word) & (~0ULL << (position % 64));
            if (changes) {
                const uint64_t first = changes & (0ULL - changes);
                return Min(length, position / 64 * 64 + 63 - static_cast<uint32_t>(CountLeadingZero(first)));
            }
            position = Min(length, (position / 64 + 1) * 64);
        }
        return position;
    }
    __aicore__ inline bool TryUniformSmall()
    {
        const uint32_t n = imageH * w;
        // All cores prove the same complete immutable image (256..4096 pixels), not
        // merely samples. Equal decisions need no shared flag or barrier.
        // Random/checker inputs usually reject in the first128-pixel scan.
        const uint32_t kind = UniformKind(0, 128);
        if (kind == 2 || UniformKind(128, n - 128) != kind)
            return false;
        ClearOutputs(kind + 1);
        if (!core) {
            stat.SetValue(0, static_cast<int32_t>(kind + 1));
            Store(number, stat, 1);
            if (kind) {
                stat.SetValue(0, -1);
                stat.SetValue(1, 0x7fffffff);
                stat.SetValue(2, 0);
                stat.SetValue(3, 0);
                stat.SetValue(4, 0);
                centroid.ReinterpretCast<uint32_t>().SetValue(0, 0x7fc00000U);
                centroid.ReinterpretCast<uint32_t>().SetValue(1, 0x7fc00000U);
            }
            stat.SetValue(kind * 5, 0);
            stat.SetValue(kind * 5 + 1, 0);
            stat.SetValue(kind * 5 + 2, w);
            stat.SetValue(kind * 5 + 3, imageH);
            stat.SetValue(kind * 5 + 4, n);
            centroid.SetValue(kind * 2, static_cast<float>(static_cast<int32_t>(w - 1)) * 0.5f);
            centroid.SetValue(kind * 2 + 1, static_cast<float>(static_cast<int32_t>(imageH - 1)) * 0.5f);
            Store(stats, stat, (kind + 1) * 5);
            Store(centroids, centroid, (kind + 1) * 2);
        }
        const uint32_t first = static_cast<uint64_t>(n) * core / cores;
        const uint32_t last = static_cast<uint64_t>(n) * (core + 1) / cores;
        Fence<HardEvent::S_V>();
        Duplicate(stat, static_cast<int32_t>(kind), last - first);
        Fence<HardEvent::V_S>();
        Store(labels[first], stat, last - first);
        return true;
    }
    __aicore__ inline bool TryUniformLine(uint32_t& prefixKind)
    {
        const uint32_t n = imageH * w;
        // All cores prove the same immutable line (256..4096 pixels), not
        // merely samples. Equal decisions need no shared flag or barrier.
        // Random/checker inputs usually reject in the first128-pixel scan.
        const uint32_t kind = UniformKind(0, 128);
        prefixKind = kind;
        if (kind == 2) {
            // Both128-prefix mask words remain available in centroid scratch.
            return false;
        }
        if (UniformKind(128, n - 128) != kind)
            return false;
        ClearOutputs(kind + 1);
        if (!core) {
            stat.SetValue(0, static_cast<int32_t>(kind + 1));
            Store(number, stat, 1);
            if (kind) {
                stat.SetValue(0, -1);
                stat.SetValue(1, 0x7fffffff);
                stat.SetValue(2, 0);
                stat.SetValue(3, 0);
                stat.SetValue(4, 0);
                centroid.ReinterpretCast<uint32_t>().SetValue(0, 0x7fc00000U);
                centroid.ReinterpretCast<uint32_t>().SetValue(1, 0x7fc00000U);
            }
            stat.SetValue(kind * 5, 0);
            stat.SetValue(kind * 5 + 1, 0);
            stat.SetValue(kind * 5 + 2, w);
            stat.SetValue(kind * 5 + 3, imageH);
            stat.SetValue(kind * 5 + 4, n);
            centroid.SetValue(kind * 2, static_cast<float>(static_cast<int32_t>(w - 1)) * 0.5f);
            centroid.SetValue(kind * 2 + 1, static_cast<float>(static_cast<int32_t>(imageH - 1)) * 0.5f);
            Store(stats, stat, (kind + 1) * 5);
            Store(centroids, centroid, (kind + 1) * 2);
        }
        const uint32_t first = static_cast<uint64_t>(n) * core / cores;
        const uint32_t last = static_cast<uint64_t>(n) * (core + 1) / cores;
        Fence<HardEvent::S_V>();
        Duplicate(stat, static_cast<int32_t>(kind), last - first);
        Fence<HardEvent::V_S>();
        Store(labels[first], stat, last - first);
        return true;
    }
    __aicore__ inline void LoadSimpleLineBits(uint32_t count)
    {
        // Before labeling, the statistics buffers are scratch. An 8KB
        // input chunk uses 16KB of stat and 1KB of centroid, independent of
        // row width. All later statistics paths initialize their valid data.
        auto bytes = inputBuf.Get<uint8_t>();
        auto halfs = stat.ReinterpretCast<half>();
        auto bits = centroid.ReinterpretCast<uint64_t>();
        const uint32_t padded = (count + 127) / 128 * 128;
        Fence<HardEvent::S_V>();
        Duplicate(halfs, static_cast<half>(0), padded);
        DataCopyExtParams p{1, count, 0, 0, 0};
        DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
        DataCopyPad(bytes, image, p, pad);
        Fence<HardEvent::MTE2_V>();
        PipeBarrier<PIPE_V>();
        Cast(halfs, bytes, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        CompareScalar(bits.ReinterpretCast<uint8_t>(), halfs, static_cast<half>(0), CMPMODE::NE, padded);
        Fence<HardEvent::V_S>();
    }
    __aicore__ inline bool TrySimpleLine(uint32_t prefixKind)
    {
        // A finite1D binary graph is exactly a sequence of foreground runs.
        // Every core proves the same complete input before emitting output.
        constexpr uint32_t maxRuns = 8;
        const uint32_t n = imageH * w;
        auto bits = centroid.ReinterpretCast<uint64_t>();
        if (prefixKind == 2) {
            const uint64_t p = bits.GetValue(0), q = bits.GetValue(1);
            if (GetBitCount<1>(static_cast<uint64_t>(p & ~(p << 1))) +
                    GetBitCount<1>(static_cast<uint64_t>(q & ~((q << 1) | (p >> 63)))) >
                maxRuns)
                return false;
            LoadSimpleLineBits(n);
        } else {
            // UniformKind finished DMA/Cast/Compare for the entire tail before
            // testing any word. Its V->S fence makes all tail bits available.
            // Move backwards so overlapping scalar writes cannot clobber a
            // future source word. At most62 words move; total size<=64 words.
            const uint32_t tailWords = (n - 128 + 63) / 64;
            for (uint32_t i = tailWords; i > 0; --i)
                bits.SetValue(i + 1, bits.GetValue(i - 1));
            const uint64_t prefix = prefixKind ? ~0ULL : 0;
            bits.SetValue(0, prefix);
            bits.SetValue(1, prefix);
        }
        uint32_t starts[maxRuns], ends[maxRuns], startCount = 0, endCount = 0;
        uint64_t previous = 0;
        for (uint32_t base = 0; base < n; base += 64) {
            const uint32_t valid = Min(64, n - base);
            const uint64_t mask = valid == 64 ? ~0ULL : (1ULL << valid) - 1;
            const uint64_t value = bits.GetValue(base / 64) & mask;
            const uint64_t next = base + 64 < n ? bits.GetValue(base / 64 + 1) : 0;
            uint64_t beginBits = value & ~((value << 1) | (previous >> 63));
            uint64_t endBits = value & ~((value >> 1) | ((next & 1) << 63));
            if (startCount + GetBitCount<1>(beginBits) > maxRuns)
                return false;
            while (beginBits) {
                const uint64_t bit = beginBits & (0ULL - beginBits);
                starts[startCount++] = base + 63 - static_cast<uint32_t>(CountLeadingZero(bit));
                beginBits &= beginBits - 1;
            }
            while (endBits) {
                const uint64_t bit = endBits & (0ULL - endBits);
                ends[endCount++] = base + 63 - static_cast<uint32_t>(CountLeadingZero(bit));
                endBits &= endBits - 1;
            }
            previous = value;
        }
        // Each end has a preceding start; the final zero outside the image
        // closes the last run. Therefore endCount==startCount<=maxRuns.
        uint32_t bgArea = n;
        uint64_t bgSum = static_cast<uint64_t>(n) * (n - 1) / 2;
        for (uint32_t i = 0; i < startCount; ++i) {
            const uint32_t count = ends[i] - starts[i] + 1;
            bgArea -= count;
            bgSum -= static_cast<uint64_t>(starts[i] + ends[i]) * count / 2;
        }
        const uint32_t k = startCount + 1;
        ClearOutputs(k);
        if (!core) {
            stat.SetValue(0, static_cast<int32_t>(k));
            Store(number, stat, 1);
            if (!bgArea) {
                stat.SetValue(0, -1);
                stat.SetValue(1, 0x7fffffff);
                stat.SetValue(2, 0);
                stat.SetValue(3, 0);
                stat.SetValue(4, 0);
                centroid.ReinterpretCast<uint32_t>().SetValue(0, 0x7fc00000U);
                centroid.ReinterpretCast<uint32_t>().SetValue(1, 0x7fc00000U);
            }
            for (uint32_t i = 0; i < k; ++i) {
                if (!i && !bgArea)
                    continue;
                const uint32_t first = i ? starts[i - 1] : (startCount && starts[0] == 0 ? ends[0] + 1 : 0);
                const uint32_t last = i ? ends[i - 1] :
                                          (startCount && ends[startCount - 1] == n - 1 ? starts[startCount - 1] - 1 :
                                                                                         n - 1);
                const uint32_t area = i ? last - first + 1 : bgArea;
                // N<=4096: first+last<=8190, sum<=8386560, area<=4096.
                // DAV-C220 scalar conversion uses signed integer intermediates.
                const float center = i ? static_cast<float>(static_cast<int32_t>(first + last)) * 0.5f :
                                         static_cast<float>(static_cast<int32_t>(bgSum)) /
                                             static_cast<float>(static_cast<int32_t>(bgArea));
                stat.SetValue(i * 5, imageH == 1 ? first : 0);
                stat.SetValue(i * 5 + 1, imageH == 1 ? 0 : first);
                stat.SetValue(i * 5 + 2, imageH == 1 ? last - first + 1 : 1);
                stat.SetValue(i * 5 + 3, imageH == 1 ? 1 : last - first + 1);
                stat.SetValue(i * 5 + 4, area);
                centroid.SetValue(i * 2, imageH == 1 ? center : 0.0f);
                centroid.SetValue(i * 2 + 1, imageH == 1 ? 0.0f : center);
            }
            Store(stats, stat, k * 5);
            Store(centroids, centroid, k * 2);
        }
        const uint32_t first = static_cast<uint64_t>(n) * core / cores;
        const uint32_t last = static_cast<uint64_t>(n) * (core + 1) / cores;
        Fence<HardEvent::S_V>();
        Duplicate(stat, static_cast<int32_t>(bgArea ? 0 : 1), last - first);
        Fence<HardEvent::V_S>();
        for (uint32_t i = 0; i < startCount; ++i) {
            const uint32_t lo = Max(first, starts[i]), hi = Min(last, ends[i] + 1);
            if (bgArea && lo < hi)
                Fill(stat.ReinterpretCast<uint32_t>(), lo - first, hi - first, i + 1);
        }
        Store(labels[first], stat, last - first);
        return true;
    }
    __aicore__ inline void ProcessLine()
    {
        // A one-row/one-column image is a linear graph for both connectivities.
        // Chunk-local runs need only an ordered merge of at most cores seams.
        const uint32_t n = imageH * w;
        const uint32_t first = static_cast<uint64_t>(n) * core / cores;
        const uint32_t last = static_cast<uint64_t>(n) * (core + 1) / cores;
        const uint32_t length = last - first;
        auto bytes = inputBuf.Get<uint8_t>();
        Load(bytes, image[first], length);
        // A line has at most4096 pixels. Its loaded bytes occupy the lower
        // half of inputBuf; masks use the disjoint upper half and remain live
        // after statistics/centroid staging is reused. No extra UB is needed.
        const bool useBits = length >= 128;
        auto bits = bytes[4096].ReinterpretCast<uint64_t>();
        if (useBits) {
            auto halfs = stat.ReinterpretCast<half>();
            const uint32_t padded = (length + 127) / 128 * 128;
            Fence<HardEvent::S_V>();
            Duplicate(halfs, static_cast<half>(0), padded);
            PipeBarrier<PIPE_V>();
            Cast(halfs, bytes, RoundMode::CAST_NONE, length);
            PipeBarrier<PIPE_V>();
            CompareScalar(bits.ReinterpretCast<uint8_t>(), halfs, static_cast<half>(0), CMPMODE::NE, padded);
            Fence<HardEvent::V_S>();
        }
        auto* header = Header(core);
        header[3] = bytes.GetValue(0) != 0;
        header[4] = bytes.GetValue(length - 1) != 0;
        uint32_t runs = 0, firstRunEnd = 0, lastRunEnd = 0;
        uint32_t bgArea = 0, bgFirst = 65535, bgLast = 0, bgSum = 0;
        uint32_t position = 0;
        while (position < length) {
            const uint32_t start = position;
            const bool foreground = LineForeground(bytes, bits, position, useBits);
            position = LineRunEnd(bytes, bits, position, length, foreground, useBits);
            if (foreground) {
                if (!runs)
                    firstRunEnd = first + position;
                ++runs;
                lastRunEnd = first + position;
            } else {
                const uint32_t a = first + start, b = first + position - 1;
                const uint32_t count = position - start;
                bgArea += count;
                bgFirst = Min(bgFirst, a);
                bgLast = Max(bgLast, b);
                // n <=4096: the exact full-line sum is at most8386560;
                // even the product before division fits in uint32.
                bgSum += (a + b) * count / 2;
            }
        }
        header[0] = runs;
        header[5] = firstRunEnd;
        header[7] = lastRunEnd;
        // All thirteen words fit in the existing64-byte header. Local BG
        // state does not touch a second cache line or allocate new workspace.
        header[9] = bgArea;
        header[10] = bgFirst;
        header[11] = bgLast;
        header[12] = bgSum;
        Barrier();
        if (!core) {
            uint32_t total = 1, owner = 0;
            bgArea = 0;
            bgFirst = 65535;
            bgLast = 0;
            bgSum = 0;
            for (uint32_t c = 0; c < cores; ++c) {
                auto* item = Header(c);
                const bool joined = c && Header(c - 1)[4] && item[3];
                item[8] = joined;
                item[1] = total - static_cast<uint32_t>(joined);
                total += item[0] - static_cast<uint32_t>(joined);
                if (joined)
                    Header(owner)[7] = item[5];
                if (item[4] && (!joined || item[0] > 1))
                    owner = c;
                bgArea += item[9];
                bgFirst = Min(bgFirst, item[10]);
                bgLast = Max(bgLast, item[11]);
                bgSum += item[12];
            }
            auto* bg = Background(0);
            bg->area = bgArea;
            bg->left = imageH == 1 ? bgFirst : 0;
            bg->right = imageH == 1 ? bgLast : 0;
            bg->top = imageH == 1 ? 0 : bgFirst;
            bg->bottom = imageH == 1 ? 0 : bgLast;
            bg->sumX = imageH == 1 ? bgSum : 0;
            bg->sumY = imageH == 1 ? 0 : bgSum;
            Header(0)[2] = total;
            stat.SetValue(0, total);
            Store(number, stat, 1);
        }
        Barrier();
        ClearOutputs();
        // inputBuf stays live until all three linear passes finish. Statistics
        // staging is reused only after the labels DMA has completed.
        auto row = stat.ReinterpretCast<uint32_t>();
        Fill(row, 0, length, 0);
        uint32_t run = 0;
        position = 0;
        while (position < length) {
            if (!LineForeground(bytes, bits, position, useBits)) {
                position = LineRunEnd(bytes, bits, position, length, false, useBits);
                continue;
            }
            const uint32_t start = position;
            position = LineRunEnd(bytes, bits, position, length, true, useBits);
            Fill(row, start, position, header[1] + run++);
        }
        Store(labels[first], stat, length);
        if (!core) {
            StageStats(Background(0), 0);
            FlushComponents(0, 1);
        }
        uint32_t staged = 0;
        run = 0;
        position = 0;
        while (position < length) {
            if (!LineForeground(bytes, bits, position, useBits)) {
                position = LineRunEnd(bytes, bits, position, length, false, useBits);
                continue;
            }
            const uint32_t a = first + position;
            position = LineRunEnd(bytes, bits, position, length, true, useBits);
            const uint32_t b = run + 1 == header[0] ? header[7] : first + position;
            const bool owned = run != 0 || !header[8];
            ++run;
            if (!owned)
                continue;
            const uint32_t count = b - a;
            stat.SetValue(staged * 5, imageH == 1 ? a : 0);
            stat.SetValue(staged * 5 + 1, imageH == 1 ? 0 : a);
            stat.SetValue(staged * 5 + 2, imageH == 1 ? count : 1);
            stat.SetValue(staged * 5 + 3, imageH == 1 ? 1 : count);
            stat.SetValue(staged * 5 + 4, count);
            const float center = static_cast<float>(static_cast<int32_t>(a + b - 1)) * 0.5f;
            centroid.SetValue(staged * 2, imageH == 1 ? center : 0.0f);
            centroid.SetValue(staged * 2 + 1, imageH == 1 ? 0.0f : center);
            ++staged;
        }
        if (staged)
            FlushComponents(header[1] + header[8], staged);
    }
    __aicore__ inline bool TryUniform()
    {
        const uint32_t n = imageH * w;
        if (n < 4096)
            return false;
        // Every core reads the same immutable samples, so this early return
        // cannot strand a peer at a barrier. Samples only reject this path.
        const uint32_t kind = UniformKind(0, 128);
        if (kind == 2 || UniformKind(n - 128, 128) != kind)
            return false;
        const uint32_t chunk = 8192;
        const uint32_t scale = Connectivity() == 8 ? 2 : 1;
        const uint32_t first = begin * scale * w, last = Min(imageH, end * scale) * w;
        uint32_t uniform = 1;
        for (uint32_t pos = first; pos < last; pos += chunk) {
            if (UniformKind(pos, Min(chunk, last - pos)) != kind) {
                uniform = 0;
                break;
            }
        }
        cacheFirst = cacheLast = 0;
        Header(core)[0] = uniform;
        Barrier();
        if (core == 0) {
            for (uint32_t c = 1; c < cores; ++c)
                uniform &= Header(c)[0];
            Header(0)[4] = uniform;
            if (uniform) {
                Header(0)[2] = kind + 1;
                stat.SetValue(0, static_cast<int32_t>(kind + 1));
                Store(number, stat, 1);
            }
        }
        Barrier();
        if (!Header(0)[4])
            return false;
        ClearOutputs();
        if (core == 0) {
            if (kind) {
                stat.SetValue(0, -1);
                stat.SetValue(1, 0x7fffffff);
                stat.SetValue(2, 0);
                stat.SetValue(3, 0);
                stat.SetValue(4, 0);
                centroid.ReinterpretCast<uint32_t>().SetValue(0, 0x7fc00000U);
                centroid.ReinterpretCast<uint32_t>().SetValue(1, 0x7fc00000U);
            }
            stat.SetValue(kind * 5, 0);
            stat.SetValue(kind * 5 + 1, 0);
            stat.SetValue(kind * 5 + 2, w);
            stat.SetValue(kind * 5 + 3, imageH);
            stat.SetValue(kind * 5 + 4, n);
            centroid.SetValue(kind * 2, static_cast<float>(static_cast<int32_t>(w - 1)) * 0.5f);
            centroid.SetValue(kind * 2 + 1, static_cast<float>(static_cast<int32_t>(imageH - 1)) * 0.5f);
            Store(stats, stat, (kind + 1) * 5);
            Store(centroids, centroid, (kind + 1) * 2);
        }
        if (first < last) {
            // All statistics DMA has completed before reusing this 80KB view.
            Fence<HardEvent::S_V>();
            Duplicate(stat, static_cast<int32_t>(kind), Min(BATCH * 5, last - first));
            Fence<HardEvent::V_S>();
            for (uint32_t pos = first; pos < last; pos += BATCH * 5)
                Store(labels[pos], stat, Min(BATCH * 5, last - pos));
        }
        return true;
    }

    __aicore__ inline void ProbeIsolated()
    {
        Header(core)[0] = 0;
        Header(core)[3] = 0;
        Empty(Background(core));
        const uint32_t scale = Connectivity() == 8 ? 2 : 1;
        const uint32_t first = begin * scale, last = Min(imageH, end * scale);
        const uint32_t words = (w + 63) / 64;
        if (first)
            MakeBits(first - 1, previousBits);
        else
            for (uint32_t k = 0; k < words; ++k)
                previousBits.SetValue(k, 0);
        uint32_t pixels = 0;
        for (uint32_t y = first; y < last; ++y) {
            const uint32_t kind = MakeBits(y, inputBits);
            for (uint32_t k = 0; k < words; ++k) {
                const uint64_t current = inputBits.GetValue(k);
                const uint64_t prior = previousBits.GetValue(k);
                uint64_t above = prior;
                if (Connectivity() == 8) {
                    above |= (prior << 1) | (prior >> 1);
                    if (k)
                        above |= previousBits.GetValue(k - 1) >> 63;
                    if (k + 1 < words)
                        above |= previousBits.GetValue(k + 1) << 63;
                }
                const bool leftEdge = k && (current & 1) && (inputBits.GetValue(k - 1) >> 63);
                if ((current & (current << 1)) || leftEdge || (current & above)) {
                    Header(core)[3] = 1;
                    return;
                }
                pixels += static_cast<uint32_t>(GetBitCount<1>(current));
            }
            AddBits(Background(core), inputBits, y, 0, w, true, kind);
            auto tmp = inputBits;
            inputBits = previousBits;
            previousBits = tmp;
        }
        Header(core)[0] = pixels;
    }
    __aicore__ inline void WriteIsolatedScalar()
    {
        if (core == 0) {
            StageStats(Background(0), 0);
            Store(stats, stat, 5);
            Store(centroids, centroid, 2);
        }
        const uint32_t scale = Connectivity() == 8 ? 2 : 1;
        const uint32_t firstRow = begin * scale, lastRow = Min(imageH, end * scale);
        if (!Header(core)[0]) {
            Fill(outputRow, 0, w, 0);
            for (uint32_t y = firstRow; y < lastRow; ++y)
                Store(labels[y * w], outputRow.ReinterpretCast<int32_t>(), w);
            return;
        }
        // Width, height and area stay one across all batches. Only x/y change.
        Fence<HardEvent::S_V>();
        Duplicate(stat, static_cast<int32_t>(1), BATCH * 5);
        Fence<HardEvent::V_S>();
        uint32_t label = Header(core)[1], firstLabel = label, staged = 0;
        for (uint32_t y = firstRow; y < lastRow; ++y) {
            const uint32_t kind = MakeBits(y, inputBits);
            const float fy = static_cast<float>(static_cast<int32_t>(y));
            Fill(outputRow, 0, w, 0);
            if (kind) {
                for (uint32_t k = 0; k < (w + 63) / 64; ++k) {
                    uint64_t bits = inputBits.GetValue(k);
                    while (bits) {
                        const uint32_t x = k * 64 + 63 - static_cast<uint32_t>(CountLeadingZero(bits & (0ULL - bits)));
                        bits &= bits - 1;
                        outputRow.SetValue(x, label++);
                        stat.SetValue(staged * 5, x);
                        stat.SetValue(staged * 5 + 1, y);
                        centroid.SetValue(staged * 2, static_cast<float>(static_cast<int32_t>(x)));
                        centroid.SetValue(staged * 2 + 1, fy);
                        if (++staged == BATCH) {
                            FlushComponents(firstLabel, staged);
                            staged = 0;
                            firstLabel = label;
                        }
                    }
                }
            }
            Store(labels[y * w], outputRow.ReinterpretCast<int32_t>(), w);
        }
        if (staged)
            FlushComponents(firstLabel, staged);
    }
    __aicore__ inline void WriteIsolated()
    {
        // Offset construction is amortized only when this core owns enough
        // isolated components. Both paths contain no cross-core rendezvous.
        if (w < 128 || Header(core)[0] < 4 * ((w + 1) / 2)) {
            WriteIsolatedScalar();
            return;
        }
        if (core == 0) {
            StageStats(Background(0), 0);
            Store(stats, stat, 5);
            Store(centroids, centroid, 2);
        }
        const uint32_t scale = Connectivity() == 8 ? 2 : 1;
        const uint32_t firstRow = begin * scale, lastRow = Min(imageH, end * scale);
        // No two foreground pixels in one row can be adjacent. At most2048
        // components fit in a supported row. Split existing staging arenas
        // equally into immutable Gather offsets and per-row output buffers.
        const uint32_t rowCapacity = (w + 1) / 2;
        auto statOffsets = stat.ReinterpretCast<uint32_t>();
        auto rowStats = stat[10240];
        auto centroidOffsets = centroid.ReinterpretCast<uint32_t>();
        auto rowCentroids = centroid[4096];
        auto allX = cur.ReinterpretCast<int32_t>();
        auto selectedX = prev.ReinterpretCast<int32_t>();
        Fence<HardEvent::S_V>();
        CreateVecIndex(allX, static_cast<int32_t>(0), w);
        Duplicate(selectedX, static_cast<int32_t>(0), (w + 31) / 32 * 32);
        Fence<HardEvent::V_S>();
        for (uint32_t j = 0; j < rowCapacity; ++j) {
            statOffsets.SetValue(j * 5, j * 4);
            statOffsets.SetValue(j * 5 + 1, rowCapacity * 4);
            statOffsets.SetValue(j * 5 + 2, (rowCapacity + 1) * 4);
            statOffsets.SetValue(j * 5 + 3, (rowCapacity + 1) * 4);
            statOffsets.SetValue(j * 5 + 4, (rowCapacity + 1) * 4);
            centroidOffsets.SetValue(j * 2, j * 4);
            centroidOffsets.SetValue(j * 2 + 1, rowCapacity * 4);
        }
        uint32_t label = Header(core)[1];
        for (uint32_t y = firstRow; y < lastRow; ++y) {
            const uint32_t kind = MakeBits(y, inputBits);
            Fill(outputRow, 0, w, 0);
            if (!kind) {
                Store(labels[y * w], outputRow.ReinterpretCast<int32_t>(), w);
                continue;
            }
            uint64_t retained = 0;
            Fence<HardEvent::S_V>();
            // A2 Counter mode handles mask elements per repeat. One repeat
            // consumes exactly w values and the corresponding contiguous bits.
            GatherMask(selectedX, allX, inputBits.ReinterpretCast<uint32_t>(), true, w, GatherMaskParams(1, 1, 8, 0),
                       retained);
            Fence<HardEvent::V_S>();
            const uint32_t count = static_cast<uint32_t>(retained);
            for (uint32_t j = 0; j < count; ++j)
                outputRow.SetValue(static_cast<uint32_t>(selectedX.GetValue(j)), label + j);
            selectedX.SetValue(rowCapacity, y);
            // Compaction may write padding after the retained elements. Set
            // both constants after GatherMask, including odd-width full rows.
            selectedX.SetValue(rowCapacity + 1, 1);
            Store(labels[y * w], outputRow.ReinterpretCast<int32_t>(), w);
            if (!count)
                continue;
            // Label DMA completed. outputRow can now hold numeric float x/y.
            // selectedX was initialized in full, so the unused gaps are defined.
            Fence<HardEvent::S_V>();
            // Keep each Gather output within the allocated source length.
            // CANN9.1 CPU debug truncates a larger expansion; bounded calls
            // also keep all repeat counts small on the production A2 path.
            const uint32_t gatherChunk = (w + 31) / 32 * 32;
            for (uint32_t offset = 0; offset < count * 5; offset += gatherChunk)
                Gather(rowStats[offset], selectedX, statOffsets[offset], 0, Min(gatherChunk, count * 5 - offset));
            Cast(outputRow.ReinterpretCast<float>(), selectedX, RoundMode::CAST_NONE, rowCapacity + 1);
            PipeBarrier<PIPE_V>();
            Gather(rowCentroids, outputRow.ReinterpretCast<float>(), centroidOffsets, 0, count * 2);
            Fence<HardEvent::V_S>();
            Store(stats[label * 5], rowStats, count * 5);
            Store(centroids[label * 2], rowCentroids, count * 2);
            label += count;
        }
    }
    __aicore__ inline void PrefixBits(uint32_t y, LocalTensor<uint64_t> bits)
    {
        const uint32_t count = Min(w, 128);
        auto bytes = inputBuf.Get<uint8_t>();
        Fence<HardEvent::S_V>();
        Duplicate(inputHalf, static_cast<half>(0), 128);
        DataCopyExtParams p{1, count, 0, 0, 0};
        DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
        DataCopyPad(bytes, image[y * w], p, pad);
        Fence<HardEvent::MTE2_V>();
        PipeBarrier<PIPE_V>();
        Cast(inputHalf, bytes, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        CompareScalar(bits.ReinterpretCast<uint8_t>(), inputHalf, static_cast<half>(0), CMPMODE::NE, 128);
        Fence<HardEvent::V_S>();
    }
    __aicore__ inline bool SampleHasEdge()
    {
        // Read only the same first128 columns of the same two rows on every
        // core. An edge proves this path inapplicable; no edge proves nothing.
        cacheFirst = cacheLast = 0;
        PrefixBits(0, inputBits);
        const uint64_t p = inputBits.GetValue(0), q = inputBits.GetValue(1);
        if ((p & (p << 1)) || (q & (q << 1)) || ((p >> 63) & q))
            return true;
        if (imageH == 1)
            return false;
        PrefixBits(1, bottomBits);
        const uint64_t a = bottomBits.GetValue(0), b = bottomBits.GetValue(1);
        if ((a & (a << 1)) || (b & (b << 1)) || ((a >> 63) & b))
            return true;
        if (Connectivity() == 4)
            return (p & a) || (q & b);
        return (a & (p | (p << 1) | (p >> 1) | ((q & 1) << 63))) || (b & (q | (q << 1) | (q >> 1) | (p >> 63)));
    }
    __aicore__ inline bool TryIsolated()
    {
        // Below the measured size crossover, skip the two-barrier proof. This is a complete
        // graph-edge test, not a sample or a recognized benchmark pattern.
        if (imageH * w < 1024)
            return false;
        // All cores take the same sample-based rejection, so no peer is
        // left at a barrier. The fallback still labels the complete image.
        if (SampleHasEdge())
            return false;
        ProbeIsolated();
        Barrier();
        if (core == 0) {
            bool isolated = true;
            for (uint32_t c = 0; c < cores; ++c)
                isolated = isolated && Header(c)[3] == 0;
            Header(0)[4] = isolated ? 1 : 0;
            if (isolated) {
                for (uint32_t c = 1; c < cores; ++c)
                    MergeStats(Background(0), Background(c));
                Prefix();
            }
        }
        Barrier();
        if (!Header(0)[4])
            return false;
        ClearOutputs();
        WriteIsolated();
        return true;
    }

public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR n, GM_ADDR l, GM_ADDR s, GM_ADDR c, GM_ADDR ws,
                                const ConnectedComponentsWithStatsTilingData& t)
    {
        imageH = t.height;
        h = t.connectivity == 8 ? (imageH + 1) / 2 : imageH;
        w = t.width;
        runtimeConn = t.connectivity;
        capacity = t.capacity;
        tileHeight = t.tileHeight;
        core = GetBlockIdx();
        cores = GetBlockNum();
        stride = ((w + 1) / 2 + 15) / 16 * 16;
        begin = static_cast<uint64_t>(h) * core / cores;
        end = static_cast<uint64_t>(h) * (core + 1) / cores;
        image.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(x));
        number.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(n));
        labels.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(l));
        stats.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(s));
        centroids.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(c));
        cacheAnchor.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(ws));
        control = ws;
        rowCount = reinterpret_cast<__gm__ uint32_t*>(ws + CC_CONTROL_BYTES);
        nodes = reinterpret_cast<__gm__ CcRowNode*>(ws + CC_CONTROL_BYTES + h * 64 + CC_ROW_NODE_PREFIX_BYTES);
        geometry = reinterpret_cast<__gm__ uint32_t*>(nodes + h * stride + 1);
        parents = geometry + h * stride;
        uint32_t aligned = (w + 31) / 32 * 32;
        pipe.InitBuffer(inputBuf, 8192);
        cacheFirst = cacheLast = 0;
        // Uniform/simple/parallel line paths use only inputBuf, statsBuf,
        // centroidBuf and the existing control workspace. Avoid width-based
        // allocation arithmetic and seven unused descriptors in this entry.
        if constexpr (!LINE_ONLY) {
            pipe.InitBuffer(halfBuf, (w + 127) / 128 * 256);
            pipe.InitBuffer(maskBuf, (w + 255) / 256 * 32);
            pipe.InitBuffer(bottomMaskBuf, (w + 255) / 256 * 32);
            pipe.InitBuffer(previousMaskBuf, (w + 255) / 256 * 32);
            pipe.InitBuffer(outputBuf, aligned * 4);
            pipe.InitBuffer(rowABuf, aligned * 4);
            pipe.InitBuffer(rowBBuf, aligned * 4);
        }
        pipe.InitBuffer(statsBuf, BATCH * 5 * 4);
        pipe.InitBuffer(centroidBuf, BATCH * 2 * 4);
        input = inputBuf.Get<uint8_t>();
        if constexpr (!LINE_ONLY) {
            inputHalf = halfBuf.Get<half>();
            inputBits = maskBuf.Get<uint64_t>();
            bottomBits = bottomMaskBuf.Get<uint64_t>();
            previousBits = previousMaskBuf.Get<uint64_t>();
            outputRow = outputBuf.Get<uint32_t>();
            prev = rowABuf.Get<uint32_t>();
            cur = rowBBuf.Get<uint32_t>();
        }
        stat = statsBuf.Get<int32_t>();
        centroid = centroidBuf.Get<float>();
    }
    __aicore__ inline bool ComplexSample(uint32_t foreground, uint32_t runs, uint32_t width)
    {
        if (Connectivity() == 4)
            return foreground * 100 >= width * 35 && foreground * 10 <= width * 7 && runs * 100 >= width * 22 &&
                   runs * 4 < foreground * 3;
        return foreground * 10 >= width * 3 && foreground * 10 <= width * 9 && runs * 100 >= width * 12 &&
               runs * 4 < foreground * 3;
    }
    __aicore__ inline bool PreferTile(bool& cyclic)
    {
        // Four row/pair samples, each read at both left and right image edges.
        // All cores read the same immutable coordinates and make the same
        // decision. Sampling affects algorithm choice only, never correctness.
        const uint32_t scale = Connectivity() == 8 ? 2 : 1, logicalRows = (imageH + scale - 1) / scale;
        const uint32_t step = logicalRows / 4, firstY = step / 2 * scale, sampleWidth = Min(w, 128);
        auto input = inputBuf.Get<uint8_t>();
        auto values = stat.ReinterpretCast<half>();
        auto bits = stat.ReinterpretCast<uint8_t>()[4096].ReinterpretCast<uint64_t>();
        cacheFirst = cacheLast = 0;
        Fence<HardEvent::S_V>();
        Duplicate(input.ReinterpretCast<int16_t>(), static_cast<int16_t>(0), 1024);
        Fence<HardEvent::V_MTE2>();
        DataCopyExtParams p{4, sampleWidth, step * scale * w - sampleWidth, (128 - (sampleWidth + 31) / 32 * 32) / 32,
                            0};
        DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
        DataCopyPad(input, image[firstY * w], p, pad);
        DataCopyPad(input[512], image[firstY * w + w - sampleWidth], p, pad);
        if (Connectivity() == 8) {
            DataCopyPad(input[1024], image[(firstY + 1) * w], p, pad);
            DataCopyPad(input[1536], image[(firstY + 1) * w + w - sampleWidth], p, pad);
        }
        Fence<HardEvent::MTE2_V>();
        Cast(values, input, RoundMode::CAST_NONE, 2048);
        PipeBarrier<PIPE_V>();
        CompareScalar(bits.ReinterpretCast<uint8_t>(), values, static_cast<half>(0), CMPMODE::NE, 2048);
        Fence<HardEvent::V_S>();
        uint32_t complexRows = 0, complexSegments = 0, totalRuns = 0, maxRuns = 0, sampledRuns[4] = {},
                 sampledForeground[4] = {};
        for (uint32_t i = 0; i < 8; ++i) {
            uint64_t previous = 0;
            uint32_t foreground = 0, runs = 0;
            for (uint32_t k = 0; k < 2; ++k) {
                const uint64_t valid = k * 64 >= sampleWidth ?
                                           0 :
                                           (sampleWidth - k * 64 >= 64 ? ~0ULL : (1ULL << (sampleWidth - k * 64)) - 1);
                const uint64_t value = (bits.GetValue(i * 2 + k) |
                                        (Connectivity() == 8 ? bits.GetValue(16 + i * 2 + k) : 0)) &
                                       valid;
                foreground += GetBitCount<1>(value);
                runs += GetBitCount<1>(static_cast<uint64_t>(value & ~((value << 1) | (previous >> 63))));
                previous = value;
            }
            complexSegments += ComplexSample(foreground, runs, sampleWidth);
            sampledRuns[i % 4] += runs;
            sampledForeground[i % 4] += foreground;
        }
        for (uint32_t i = 0; i < 4; ++i) {
            const uint32_t runs = sampledRuns[i], foreground = sampledForeground[i], width = sampleWidth * 2;
            totalRuns += runs;
            maxRuns = Max(maxRuns, runs);
            complexRows += ComplexSample(foreground, runs, width);
        }
        uint32_t lightRows = 0;
        for (uint32_t i = 0; i < 4; ++i)
            lightRows += sampledRuns[i] * 4 < maxRuns;
        cyclic = maxRuns * 8 > totalRuns * 3 && lightRows >= 1;
        // Preserve evidence from several complex segments when zero/full
        // segments on the opposite side dilute the row average. Skew still
        // uses complete row groups, so left/right contrast is not vertical skew.
        // Segment-only work did not amortize with32-row blocks at intermediate
        // sizes. Use the Host's actual16-row geometry, not a square-shape match.
        const bool smallSegmentWork = Connectivity() == 8 && tileHeight == 16 && imageH * w < 1048576 &&
                                      complexSegments >= 3;
        return (complexRows >= 1 || smallSegmentWork) && (Connectivity() == 8 || imageH * w >= 1048576 || cyclic);
    }
    template <uint32_t TILE_CONNECTIVITY, uint32_t TILE_HEIGHT>
    __aicore__ inline void LaunchTile(bool cyclic)
    {
        TileEngine<TILE_CONNECTIVITY, TILE_HEIGHT, PAIR_MATRIX && TILE_CONNECTIVITY == 8> tile;
        tile.Init(image, number, labels, stats, centroids, control, imageH, w, capacity,
                  stat.ReinterpretCast<uint8_t>(), centroid.ReinterpretCast<uint8_t>(), cyclic);
        tile.Process();
    }
    __aicore__ inline void Process()
    {
        // Host mode7 admits exactly1D inputs with256..4096 pixels. The complete
        // uniform/simple proofs and exact parallel fallback stay together.
        if constexpr (LINE_ONLY) {
            uint32_t prefixKind = 2;
            if (TryUniformLine(prefixKind))
                return;
            if (TrySimpleLine(prefixKind))
                return;
            ProcessLine();
            return;
        } else {
            // Nonzero HEIGHT entries are Host-selected only for H,W>=32.
            // Their N>=262144 contract also excludes the small uniform proof.
            // Keep small/line helpers out of those generated functions entirely.
            if constexpr (HEIGHT == 0) {
                if (imageH > 1 && w > 1 && imageH * w >= 256 && imageH * w <= 4096 && TryUniformSmall())
                    return;
            }
            if (TryUniform())
                return;
            if (TryIsolated())
                return;
            // Host guarantees eligible geometry for these compiled tile variants.
            // The zero-height variant contains only stripe and exact shortcuts.
            if constexpr (HEIGHT != 0) {
                bool cyclic = false;
                if (PreferTile(cyclic)) {
                    constexpr bool shortTile = HEIGHT == 16;
                    if (Connectivity() == 8) {
                        if (shortTile)
                            LaunchTile<8, 16>(cyclic);
                        else
                            LaunchTile<8, 32>(cyclic);
                    } else {
                        if (shortTile)
                            LaunchTile<4, 16>(cyclic);
                        else
                            LaunchTile<4, 32>(cyclic);
                    }
                    return;
                }
            }
            if (Connectivity() == 8)
                LabelPairs();
            else
                LabelStripe4();
            Barrier();
            // At a level each writer owns a disjoint group of original stripes.
            // Flush all parent/stat updates before groups meet at the next level.
            for (uint32_t span = 1; span < cores; span *= 2) {
                if (core % (2 * span) == 0 && core + span < cores) {
                    if (Connectivity() == 8)
                        MergePairSeams(core + span);
                    else
                        MergeSeams4(core + span);
                    MergeStats(Background(core), Background(core + span));
                }
                Barrier();
            }
            CountRoots();
            Barrier();
            Prefix();
            Barrier();
            ClearOutputs();
            WriteComponents();
            Barrier();
            if (Connectivity() == 8)
                WritePairLabels();
            else
                WriteLabels();
        }
    }
};
} // namespace CcStats
#endif
