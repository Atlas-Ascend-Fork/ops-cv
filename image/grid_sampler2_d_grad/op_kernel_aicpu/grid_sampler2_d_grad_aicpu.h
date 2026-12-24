/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AICPU_KERNELS_GRID_SAMPLER2_D_GRAD_AICPU_H_
#define AICPU_KERNELS_GRID_SAMPLER2_D_GRAD_AICPU_H_

#include <securec.h>

#include <algorithm>
#include <array>
#include <bitset>
#include <cmath>
#include <cstring>
#include <iostream>
#include <type_traits>
#include <vector>

#include "Eigen/Core"
#include "cpu_kernel.h"
#include "utils/kernel_util.h"

namespace aicpu {
enum class GridInterp { Bilinear, Nearest };
enum class GridPadding { Zeros, Border, Reflection };

class GridSampler2DGradCpuKernel : public CpuKernel {
public:
    GridSampler2DGradCpuKernel() = default;
    ~GridSampler2DGradCpuKernel() override = default;
    uint32_t Compute(CpuKernelContext& ctx) override;

private:
    template <typename T>
    uint32_t GridSampler2DGradCompute(CpuKernelContext& ctx);

    uint32_t GridSampler2DGradComputeHalf(CpuKernelContext& ctx);
};

namespace vecbit {
template <size_t n>
struct int_of_size;

#define DEFINE_INT_OF_SIZE(int_t)       \
    template <>                         \
    struct int_of_size<sizeof(int_t)> { \
        using type = int_t;             \
    }

DEFINE_INT_OF_SIZE(int64_t);
DEFINE_INT_OF_SIZE(int32_t);
DEFINE_INT_OF_SIZE(int16_t);
DEFINE_INT_OF_SIZE(int8_t);

#undef DEFINE_INT_OF_SIZE

template <typename T>
using int_same_size_t = typename int_of_size<sizeof(T)>::type;
template <class T>
struct Vecbit {
private:
    T values[INPUT_NUM32 / sizeof(T)];

public:
    using value_type = T;
    static constexpr int size() { return 32 / sizeof(T); }
    Vecbit() : values{0} {}
    explicit Vecbit(T val)
    {
        for (int i = 0; i != size(); i++) {
            values[i] = val;
        }
    }

    template <typename... Args, typename std::enable_if<(sizeof...(Args) == size()), void>::type>
    explicit Vecbit(Args... vals)
    {
        values = {vals...};
    }

    Vecbit<T> trunc() const { return map(std::trunc); }
    static Vecbit<T> readu(const void* ptr)
    {
        Vecbit vec;
        if (memcpy_s(vec.values, INPUT_NUM32, ptr, INPUT_NUM32) != EOK) {
            KERNEL_LOG_ERROR("Vecbit readu memcpy_s failed.");
        }
        return vec;
    }
    static Vecbit<T> readu(const void* ptr, int64_t count)
    {
        Vecbit vec;
        if (memcpy_s(vec.values, count * sizeof(T), ptr, count * sizeof(T)) != EOK) {
            KERNEL_LOG_ERROR("Vecbit readu(count) memcpy_s failed.");
        }
        return vec;
    }
    uint32_t saved(void* ptr, int count = size()) const
    {
        if (memcpy_s(ptr, count * sizeof(T), values, count * sizeof(T)) != EOK) {
            KERNEL_LOG_ERROR("Vecbit saved memcpy_s failed.");
            return KERNEL_STATUS_INNER_ERROR;
        }
        return KERNEL_STATUS_OK;
    }
    const T& operator[](int index) const { return values[index]; }
    T& operator[](int index) { return values[index]; }
    int zero_mask() const
    {
        int zero_m = 0;
        for (int i = 0; i < size(); ++i) {
            if (values[i] == static_cast<T>(0)) {
                zero_m |= (1 << i);
            }
        }
        return zero_m;
    }
    Vecbit<T> map(T (*fun)(T)) const
    {
        Vecbit<T> result;
        for (int64_t i = 0; i != size(); i++) {
            result[i] = fun(values[i]);
        }
        return result;
    }
    template <typename also_abs = T, typename std::enable_if<!std::is_floating_point<also_abs>::value, int>::type = 0>
    Vecbit<T> abs() const
    {
        static_assert(std::is_same<also_abs, T>::value, "also_abs must be T");
        return map([](T x) -> T { return x < static_cast<T>(0) ? -x : x; });
    }
    template <typename real_abs = T, typename std::enable_if<std::is_floating_point<real_abs>::value, int>::type = 0>
    Vecbit<T> abs() const
    {
        static_assert(std::is_same<real_abs, T>::value, "real_abs must be T");
        return map(std::abs);
    }
    static Vecbit<T> mixture(const Vecbit<T>& a, const Vecbit<T>& b, const Vecbit<T>& mask)
    {
        Vecbit dat;
        int_same_size_t<T> buffer[size()];
        mask.saved(buffer);
        for (int64_t i = 0; i < size(); i++) {
            if (buffer[i] & 0x01) {
                dat[i] = b[i];
            } else {
                dat[i] = a[i];
            }
        }
        return dat;
    }
    static Vecbit<T> arange(T base = static_cast<T>(0), T step = static_cast<T>(1))
    {
        Vecbit vec;
        for (int64_t i = 0; i < size(); i++) {
            vec.values[i] = base + i * step;
        }
        return vec;
    }
    static Vecbit<T> set(const Vecbit<T>& a, const Vecbit<T>& b, int64_t count = size())
    {
        Vecbit dat;
        for (int64_t i = 0; i < size(); i++) {
            if (i < count) {
                dat[i] = b[i];
            } else {
                dat[i] = a[i];
            }
        }
        return dat;
    }
    Vecbit<T> floor() const
    {
        Vecbit<T> result;
        for (int64_t i = 0; i != size(); i++) {
            result[i] = std::floor(values[i]);
        }
        return result;
    }

    inline T round_impl(T z) { return std::nearbyint(z); }
    Vecbit<T> round() const
    {
        Vecbit<T> result;
        for (int64_t i = 0; i != size(); i++) {
            result[i] = std::nearbyint(values[i]);
        }
        return result;
    }
    Vecbit<T> operator==(const Vecbit<T>& also) const { return bit_cal(also, std::equal_to<T>()); }
    Vecbit<T> operator!=(const Vecbit<T>& also) const { return bit_cal(also, std::not_equal_to<T>()); }
    Vecbit<T> operator>=(const Vecbit<T>& also) const { return bit_cal(also, std::greater_equal<T>()); }
    Vecbit<T> operator<=(const Vecbit<T>& also) const { return bit_cal(also, std::less_equal<T>()); }
    Vecbit<T> operator>(const Vecbit<T>& also) const { return bit_cal(also, std::greater<T>()); }
    Vecbit<T> operator<(const Vecbit<T>& also) const { return bit_cal(also, std::less<T>()); }

private:
    template <typename Op>
    inline Vecbit<T> bit_cal(const Vecbit<T>& also, Op op) const
    {
        Vecbit<T> dat;
        for (int64_t i = 0; i != size(); i++) {
            int memset_val = op(values[i], also.values[i]) ? 0xFF : 0;
            if (memset_s(static_cast<void*>(dat.values + i), sizeof(T), memset_val, sizeof(T)) != EOK) {
                KERNEL_LOG_ERROR("Vecbit bit_cal memset_s failed.");
            }
        }
        return dat;
    }
};

template <class T>
Vecbit<T> inline operator+(const Vecbit<T>& dat1, const Vecbit<T>& dat2)
{
    Vecbit<T> dat3 = Vecbit<T>();
    for (int i = 0; i != Vecbit<T>::size(); i++) {
        dat3[i] = dat1[i] + dat2[i];
    }
    return dat3;
}
template <class T>
Vecbit<T> operator-(const Vecbit<T>& dat_a, const Vecbit<T>& dat_b)
{
    Vecbit<T> dat_c = Vecbit<T>();
    for (int i = 0; i != Vecbit<T>::size(); i++) {
        dat_c[i] = dat_a[i] - dat_b[i];
    }
    return dat_c;
}
template <class T>
Vecbit<T> inline operator*(const Vecbit<T>& dat_a, const Vecbit<T>& dat_b)
{
    Vecbit<T> dat_c = Vecbit<T>();
    for (int i = 0; i != Vecbit<T>::size(); i++) {
        dat_c[i] = dat_a[i] * dat_b[i];
    }
    return dat_c;
}
template <class T>
Vecbit<T> inline operator/(const Vecbit<T>& a, const Vecbit<T>& b)
{
    Vecbit<T> c = Vecbit<T>();
    for (int i = 0; i != Vecbit<T>::size(); i++) {
        c[i] = a[i] / b[i];
    }
    return c;
}
template <class T>
inline Vecbit<T> operator&(const Vecbit<T>& a, const Vecbit<T>& b)
{
    return bit_wise(a, b, std::bit_and<int_same_size_t<T>>());
}
template <class T>
inline Vecbit<T> operator^(const Vecbit<T>& a, const Vecbit<T>& b)
{
    return bit_wise(a, b, std::bit_xor<int_same_size_t<T>>());
}
#define SCALEIF scale == INPUT_NUM1 || scale == INPUT_NUM2 || scale == INPUT_NUM4 || scale == INPUT_NUM8
template <int64_t scale = 1, typename T = void>
typename std::enable_if<SCALEIF, Vecbit<T>>::type gather(T const* base_addr, const Vecbit<int_same_size_t<T>>& vindex)
{
    static constexpr int len = Vecbit<T>::size();
    int_same_size_t<T> index_arr[len];
    vindex.saved(static_cast<void*>(index_arr));
    T buffer[len];
    for (int64_t i = 0; i < len; i++) {
        buffer[i] = base_addr[index_arr[i] * scale / sizeof(T)];
    }
    return Vecbit<T>::readu(static_cast<void*>(buffer));
}
template <int64_t scale = 1, typename T = void>
typename std::enable_if<SCALEIF, Vecbit<T>>::type inline mask_gather(const Vecbit<T>& src, T const* base_addr,
                                                                     const Vecbit<int_same_size_t<T>>& vindex,
                                                                     Vecbit<T>& mask)
{
    static constexpr int len = Vecbit<T>::size();
    T src_arr[len];
    int_same_size_t<T> mask_arr[len]; // use int type so we can logical and
    int_same_size_t<T> index_arr[len];
    src.saved(static_cast<void*>(src_arr));
    mask.saved(static_cast<void*>(mask_arr));
    vindex.saved(static_cast<void*>(index_arr));
    T buffer[len];
    for (int64_t i = 0; i < len; i++) {
        if (mask_arr[i] & 0x01) { // check highest bit
            buffer[i] = base_addr[index_arr[i] * scale / sizeof(T)];
        } else {
            buffer[i] = src_arr[i];
        }
    }
    mask = Vecbit<T>(); // "zero out" mask
    return Vecbit<T>::readu(static_cast<void*>(buffer));
}
template <typename T>
inline Vecbit<int_same_size_t<T>> convert_to_int_of_same_size(const Vecbit<T>& src)
{
    static constexpr int len = Vecbit<T>::size();
    T src_arr[len];
    src.saved(static_cast<void*>(src_arr));
    int_same_size_t<T> buffer[len];
    for (int64_t i = 0; i < len; i++) {
        buffer[i] = static_cast<int_same_size_t<T>>(src_arr[i]);
    }
    return Vecbit<int_same_size_t<T>>::readu(static_cast<void*>(buffer));
}
template <typename dst_t, typename src_t>
struct CastImpl {
    static inline Vecbit<dst_t> apply(const Vecbit<src_t>& src)
    {
        src_t src_arr[Vecbit<src_t>::size()];
        src.saved(static_cast<void*>(src_arr));
        return Vecbit<dst_t>::readu(static_cast<const void*>(src_arr));
    }
};
template <typename T>
struct CastImpl<T, T> {
    static inline Vecbit<T> apply(const Vecbit<T>& src) { return src; }
};
#define RETURNTYPE std::enable_if<Vecbit<T>::size() % INPUT_NUM2 == 0, std::pair<Vecbit<T>, Vecbit<T>>>::type
template <typename T>
inline typename RETURNTYPE deinterleave2(const Vecbit<T>& a, const Vecbit<T>& b)
{
    static constexpr int len = Vecbit<T>::size();
    static constexpr int half_len = len / 2;
    T a_arr[len];
    T b_arr[len];
    T buffer1[len];
    T buffer2[len];
    a.saved(static_cast<void*>(a_arr));
    b.saved(static_cast<void*>(b_arr));
    for (int64_t i = 0; i < half_len; i++) {
        buffer1[i] = a_arr[i * INPUT_NUM2];
        buffer1[half_len + i] = b_arr[i * INPUT_NUM2];
        buffer2[i] = a_arr[i * INPUT_NUM2 + 1];
        buffer2[half_len + i] = b_arr[i * INPUT_NUM2 + 1];
    }
    return std::make_pair(Vecbit<T>::readu(static_cast<void*>(buffer1)), Vecbit<T>::readu(static_cast<void*>(buffer2)));
}
template <typename T>
inline typename RETURNTYPE interleave2(const Vecbit<T>& a, const Vecbit<T>& b)
{
    static constexpr int len = Vecbit<T>::size();
    static constexpr int half_len = len / 2;
    T a_arr[len];
    T b_arr[len];
    T buffer1[len];
    T buffer2[len];
    a.saved(static_cast<void*>(a_arr));
    b.saved(static_cast<void*>(b_arr));
    for (int64_t i = 0; i < half_len; i++) {
        buffer1[i * INPUT_NUM2] = a_arr[i];
        buffer1[i * INPUT_NUM2 + 1] = b_arr[i];
        buffer2[i * INPUT_NUM2] = a_arr[half_len + i];
        buffer2[i * INPUT_NUM2 + 1] = b_arr[half_len + i];
    }
    return std::make_pair(Vecbit<T>::readu(static_cast<void*>(buffer1)), Vecbit<T>::readu(static_cast<void*>(buffer2)));
}

template <typename dst_t, typename src_t>
inline Vecbit<dst_t> cast(const Vecbit<src_t>& src)
{
    return CastImpl<dst_t, src_t>::apply(src);
}

template <typename T>
inline bool _isnan(T val)
{
    return std::isnan(T(val));
}
template <class T>
Vecbit<T> inline maximum(const Vecbit<T>& a, const Vecbit<T>& b)
{
    Vecbit<T> c = Vecbit<T>();
    for (int i = 0; i != Vecbit<T>::size(); i++) {
        c[i] = (a[i] > b[i]) ? a[i] : b[i];
        if (_isnan(a[i])) {
            c[i] = a[i];
        }
    }
    return c;
}
template <typename T>
Vecbit<T> inline minimum(const Vecbit<T>& a, const Vecbit<T>& b)
{
    Vecbit<T> c = Vecbit<T>();
    for (int i = 0; i != Vecbit<T>::size(); i++) {
        c[i] = (a[i] < b[i]) ? a[i] : b[i];
        if (_isnan(a[i])) {
            c[i] = a[i];
        }
    }
    return c;
}
template <class T, typename Op>
inline Vecbit<T> bit_wise(const Vecbit<T>& a, const Vecbit<T>& b, Op op)
{
    using intT = int_same_size_t<T>;
    intT buffer[Vecbit<T>::size()];
    for (int i = 0; i != Vecbit<T>::size(); i++) {
        auto a_val = a[i];
        auto b_val = b[i];
        intT* i_a_ptr = reinterpret_cast<intT*>(&a_val);
        intT* i_b_ptr = reinterpret_cast<intT*>(&b_val);
        buffer[i] = op(*i_a_ptr, *i_b_ptr);
    }
    return Vecbit<T>::readu(buffer);
}
} // namespace vecbit

template <typename T, size_t N>
class TensorAcc {
public:
    explicit TensorAcc(T* data_, int64_t* sizes_, int64_t* strides_) : dataptr(data_), sizes(sizes_), strides(strides_)
    {}
    TensorAcc(const TensorAcc& tacc)
    {
        this->dataptr = tacc.dataptr;
        this->sizes = tacc.sizes;
        this->strides = tacc.strides;
    }
    TensorAcc& operator=(const TensorAcc& also)
    {
        this->dataptr = also.dataptr;
        this->sizes = also.sizes;
        this->strides = also.strides;
    }
    int64_t stride(int64_t i) const { return strides[i]; }
    int64_t size(int64_t i) const { return sizes[i]; }
    T* data() { return dataptr; }
    const T* data() const { return dataptr; }
    TensorAcc<T, N - 1> operator[](int64_t i)
    {
        return TensorAcc<T, N - 1>(this->dataptr + this->strides[0] * i, this->sizes + 1, this->strides + 1);
    }

    const TensorAcc<T, N - 1> operator[](int64_t i) const
    {
        return TensorAcc<T, N - 1>(this->dataptr + this->strides[0] * i, this->sizes + 1, this->strides + 1);
    }
    ~TensorAcc() {}

private:
    T* dataptr;
    int64_t* sizes;
    int64_t* strides;
};

template <typename T, size_t N>
TensorAcc<T, N> accessor(Tensor* TensorPtr, int64_t* sizes, int64_t* strid)
{
    static_assert(N > 0, "accessor is used for indexing tensor, for scalars use *data_ptr<T>()");
    T* data_ptr = static_cast<T*>(TensorPtr->GetData());
    auto input_shape = TensorPtr->GetTensorShape();
    auto sizess = input_shape->GetDimSizes();
    int64_t stride_tmp = 1;
    for (int64_t i = N - 1; i > -1; --i) {
        strid[i] = stride_tmp;
        stride_tmp *= static_cast<int64_t>(sizess[i]);
    }
    for (size_t k = 0; k < N; ++k)
        sizes[k] = sizess[k];
    return TensorAcc<T, N>(data_ptr, sizes, strid);
}

using namespace vecbit;
bool geometry_is_contiguous(std::array<int64_t, INPUT_NUM4> dims, std::array<int64_t, INPUT_NUM4> spans)
{
    int64_t dim = dims.size();
    int64_t expec_span = 1;
    bool con_isempty = true;
    for (int64_t i = dim - 1; i >= 0; i--) {
        if (dims[i] == 0) {
            return true;
        }
        if (con_isempty) {
            if (dims[i] != 1 && spans[i] != expec_span) {
                con_isempty = false;
            }
            expec_span *= dims[i];
        }
    }
    return con_isempty;
}

template <typename T, bool align_corners>
struct PositionBase;

template <typename T>
struct PositionBase<T, true> {
    using Vec = vecbit::Vecbit<T>;
    const T max_val;
    const T scaling_factor;
    const T low;
    const T twice_span;
    const bool empty;

    explicit PositionBase(int64_t size)
        : max_val(static_cast<T>(size - 1)),
          scaling_factor(static_cast<T>(size - 1) / INPUT_NUM2),
          low(static_cast<T>(0)),
          twice_span(static_cast<T>(size - 1) * INPUT_NUM2),
          empty(size <= 1)
    {}

    inline Vec unnormalize(const Vec& in) const { return (in + Vec(1)) * Vec(scaling_factor); }

    inline Vec cut_axis(const Vec& in) const { return minimum(Vec(max_val), maximum(in, Vec(0))); }
    inline std::pair<Vec, Vec> cut_axis_get_grad(const Vec& in) const
    {
        using int_t = int_same_size_t<T>;
        auto bind_no = maximum(in, Vec(0));
        auto in_bind = cast<T>(cast<int_t>(bind_no) != cast<int_t>(Vec(0)));
        auto minres = minimum(bind_no, Vec(max_val));
        auto in_bind_hi = cast<T>(cast<int_t>(minres) != cast<int_t>(Vec(max_val)));
        return std::make_pair(minres, in_bind & in_bind_hi);
    }

    inline Vecbit<T> ref_frame(const Vecbit<T>& in) const
    {
        if (empty) {
            return Vec(0);
        }
        Vec two_stride(twice_span);
        auto pos_val = in.abs();
        auto freal_turn = pos_val / two_stride;
        auto real_turn = freal_turn.trunc();
        auto extra_val = pos_val - real_turn * two_stride;
        return minimum(extra_val, two_stride - extra_val);
    }

    inline std::pair<Vecbit<T>, Vecbit<T>> ref_frame_get_grad(const Vecbit<T>& in) const
    {
        if (empty) {
            return std::make_pair(Vec(0), Vec(0));
        }
        Vec two_stride(twice_span);
        auto neg_in = in < Vec(0);
        auto pos_val = in.abs();
        auto freal_turn = pos_val / two_stride;
        auto real_turn = freal_turn.trunc();

        auto extra_val = pos_val - real_turn * two_stride;
        auto reflected_extra_val = two_stride - extra_val;
        auto singal_turn = extra_val > reflected_extra_val;

        return std::make_pair(Vec::mixture(extra_val, reflected_extra_val, singal_turn),
                              Vec::mixture(Vec(1), Vec(-1), singal_turn ^ neg_in));
    }
};

template <typename T>
struct PositionBase<T, false> {
    using Vec = Vecbit<T>;
    const T max_val;
    const T scaling_factor;
    const T low;
    const T twice_span;
    const bool empty; // only used when align_corners=True

    explicit PositionBase(int64_t size)
        : max_val(static_cast<T>(size - 1)),
          scaling_factor(static_cast<T>(size) / 2),
          low(static_cast<T>(-0.5)),
          twice_span(static_cast<T>(size) * 2),
          empty(size <= 0)
    {}

    inline Vec unnormalize(const Vec& in) const { return (in + Vec(1)) * Vec(scaling_factor) - Vec(0.5); }

    inline Vec cut_axis(const Vec& in) const { return minimum(Vec(max_val), maximum(in, Vec(0))); }
    inline std::pair<Vec, Vec> cut_axis_get_grad(const Vec& in) const
    {
        using int_t = int_same_size_t<T>;
        auto bind_no = maximum(in, Vec(0));
        auto in_bind = cast<T>(cast<int_t>(bind_no) != cast<int_t>(Vec(0)));
        auto res = minimum(bind_no, Vec(max_val));
        auto in_bind_hi = cast<T>(cast<int_t>(res) != cast<int_t>(Vec(max_val)));
        return std::make_pair(res, in_bind & in_bind_hi);
    }

    inline Vec ref_frame(const Vec& in) const
    {
        Vec two_stride(twice_span), lesser_vec(low);
        auto pos_val = (in - lesser_vec).abs();
        auto freal_turn = pos_val / two_stride;
        auto real_turn = freal_turn.trunc();
        auto extra_val = pos_val - real_turn * two_stride;
        return minimum(extra_val, two_stride - extra_val) + lesser_vec;
    }

    inline std::pair<Vecbit<T>, Vecbit<T>> ref_frame_get_grad(const Vecbit<T>& in) const
    {
        Vec two_stride(twice_span), lesser_vec(low);
        Vec in_minus_lesser = in - lesser_vec;
        auto neg_in = in_minus_lesser < Vec(0);
        auto pos_val = in_minus_lesser.abs();
        auto freal_turn = pos_val / two_stride;
        auto real_turn = freal_turn.trunc();

        auto extra_val = pos_val - real_turn * two_stride;
        auto reflected_extra_val = two_stride - extra_val;
        auto singal_turn = extra_val > reflected_extra_val;
        auto boolex = singal_turn ^ neg_in;
        return std::make_pair(Vec::mixture(extra_val, reflected_extra_val, singal_turn) + lesser_vec,
                              Vec::mixture(Vec(1), Vec(-1), boolex));
    }
};

template <typename T, GridPadding padding, bool align_corners>
struct Position;

template <typename T, bool align_corners>
struct Position<T, GridPadding::Zeros, align_corners> : PositionBase<T, align_corners> {
    using Vec = Vecbit<T>;
    using PositionBase<T, align_corners>::unnormalize;
    using PositionBase<T, align_corners>::scaling_factor;

    using PositionBase<T, align_corners>::PositionBase;

    inline Vec apply(const Vec& in) const { return unnormalize(in); }

    inline std::pair<Vec, Vec> apply_get_grad(const Vec& in) const
    {
        return std::make_pair(unnormalize(in), Vec(scaling_factor));
    }
};

template <typename T, bool align_corners>
struct Position<T, GridPadding::Border, align_corners> : PositionBase<T, align_corners> {
    using Vec = Vecbit<T>;
    using PositionBase<T, align_corners>::unnormalize;
    using PositionBase<T, align_corners>::cut_axis;
    using PositionBase<T, align_corners>::cut_axis_get_grad;
    using PositionBase<T, align_corners>::scaling_factor;

    using PositionBase<T, align_corners>::PositionBase;

    inline Vec apply(const Vec& in) const { return cut_axis(unnormalize(in)); }

    inline std::pair<Vec, Vec> apply_get_grad(const Vec& in) const
    {
        Vec res, grad_cut;
        std::tie(res, grad_cut) = cut_axis_get_grad(unnormalize(in));
        return std::make_pair(res, grad_cut & Vec(scaling_factor));
    }
};

template <typename T, bool align_corners>
struct Position<T, GridPadding::Reflection, align_corners> : PositionBase<T, align_corners> {
    using Vec = Vecbit<T>;
    using PositionBase<T, align_corners>::unnormalize;
    using PositionBase<T, align_corners>::cut_axis;
    using PositionBase<T, align_corners>::cut_axis_get_grad;
    using PositionBase<T, align_corners>::ref_frame;
    using PositionBase<T, align_corners>::ref_frame_get_grad;
    using PositionBase<T, align_corners>::scaling_factor;

    using PositionBase<T, align_corners>::PositionBase;

    inline Vec apply(const Vec& in) const
    {
        auto result = ref_frame(unnormalize(in));
        result = cut_axis(result);
        return result;
    }

    inline std::pair<Vec, Vec> apply_get_grad(const Vec& in) const
    {
        Vec result, grad_refl, grad_cut, grad(scaling_factor);
        std::tie(result, grad_refl) = ref_frame_get_grad(unnormalize(in));
        grad = grad_refl * grad;
        std::tie(result, grad_cut) = cut_axis_get_grad(result);
        grad = grad_cut & grad;
        return std::make_pair(result, grad);
    }
};

template <typename T>
inline void mask_scatter_add(const T* src, T* base_addr, const int_same_size_t<T>* offsets,
                             const int_same_size_t<T>* mask, int64_t len)
{
    for (int64_t i = 0; i < len; i++) {
        if (mask[i] & 0x01) {
            base_addr[offsets[i]] += src[i];
        }
    }
}

template <typename T, int spatial_dim, GridInterp interp, GridPadding padding, bool align_corners>
struct ApplyGridSample;

template <typename T, GridPadding padding, bool align_corners>
struct ApplyGridSample<T, INPUT_NUM2, GridInterp::Bilinear, padding, align_corners> {
    using integer_t = int_same_size_t<T>;
    using iVec = Vecbit<integer_t>;
    using Vec = Vecbit<T>;

    const int64_t inp_Hval;
    const int64_t inp_Wval;
    const int64_t inp_sH;
    const int64_t inp_sW;
    const int64_t C;
    const int64_t inp_sC;
    const Position<T, padding, align_corners> compute_H;
    const Position<T, padding, align_corners> compute_W;
    const bool must_in_bound = GridPadding::Zeros != padding;

    ApplyGridSample(const TensorAcc<T, INPUT_NUM4>& input)
        : inp_Hval(input.size(INPUT_NUM2)),
          inp_Wval(input.size(INPUT_NUM3)),
          inp_sH(input.stride(2)),
          inp_sW(input.stride(3)),
          C(input.size(1)),
          inp_sC(input.stride(1)),
          compute_H(input.size(2)),
          compute_W(input.size(3))
    {}
    inline std::tuple<Vec, Vec, Vec, Vec, Vec, Vec, Vec, Vec, Vec, Vec, Vec, Vec, iVec, iVec> compute_interp_params(
        const Vec& x, const Vec& y) const
    {
        auto x_w_val = x.floor();
        auto y_n_val = y.floor();
        auto w = x - x_w_val;
        auto e = Vec(1) - w;
        auto n = y - y_n_val;
        auto s = Vec(1) - n;
        auto nw = s * e;
        auto ne = s * w;
        auto sw = n * e;
        auto se = n * w;
        auto i_x_w = convert_to_int_of_same_size(x_w_val);
        auto i_y_n = convert_to_int_of_same_size(y_n_val);
        auto i_x_e = i_x_w + iVec(1);
        auto i_y_s = i_y_n + iVec(1);
        auto w_mask = must_in_bound ? iVec(-1) : (i_x_w > iVec(-1)) & (i_x_w < iVec(inp_Wval)); // true = all ones
        auto n_mask = must_in_bound ? iVec(-1) : (i_y_n > iVec(-1)) & (i_y_n < iVec(inp_Hval)); // true = all ones
        auto e_mask = must_in_bound ? (i_x_e < iVec(inp_Wval)) : (i_x_e > iVec(-1)) & (i_x_e < iVec(inp_Wval));
        auto s_mask = must_in_bound ? (i_y_s < iVec(inp_Hval)) : (i_y_s > iVec(-1)) & (i_y_s < iVec(inp_Hval));
        auto nw_mask = cast<T>(must_in_bound ? iVec(-1) : (w_mask & n_mask));
        auto ne_mask = cast<T>(e_mask & n_mask);
        auto sw_mask = cast<T>(w_mask & s_mask);
        auto se_mask = cast<T>(e_mask & s_mask);

        return std::make_tuple(n, s, w, e, nw, ne, sw, se, nw_mask, ne_mask, sw_mask, se_mask, i_y_n, i_x_w);
    }

    inline void backward(TensorAcc<T, INPUT_NUM3>& gInp_slice, TensorAcc<T, INPUT_NUM3>& gGrid_slice,
                         const TensorAcc<T, 3>& gOut_slice, const TensorAcc<T, 3>& inp_slice, int64_t offset,
                         const Vec& grid_x, const Vec& grid_y, int64_t len) const
    {
        Vec x, y, gx_mult_vec, gy_mult_vec;
        std::tie(x, gx_mult_vec) = compute_W.apply_get_grad(grid_x);
        std::tie(y, gy_mult_vec) = compute_H.apply_get_grad(grid_y);

        Vec n, s, w, e, nw, ne, sw, se, nw_mask, ne_mask, sw_mask, se_mask;
        iVec i_y_n, i_x_w;

        std::tie(n, s, w, e, nw, ne, sw, se, nw_mask, ne_mask, sw_mask, se_mask, i_y_n, i_x_w) = compute_interp_params(
            x, y);

        auto i_nw_offset = i_y_n * iVec(inp_sH) + i_x_w * iVec(inp_sW);
        auto i_ne_offset = i_nw_offset + iVec(inp_sW);
        auto i_sw_offset = i_nw_offset + iVec(inp_sH);
        auto i_se_offset = i_sw_offset + iVec(inp_sW);

        auto i_gInp_nw_offset = i_y_n * iVec(inp_Wval) + i_x_w;
        auto i_gInp_ne_offset = i_gInp_nw_offset + iVec(1);
        auto i_gInp_sw_offset = i_gInp_nw_offset + iVec(inp_Wval);
        auto i_gInp_se_offset = i_gInp_sw_offset + iVec(1);
        integer_t i_gInp_nw_offset_arr[iVec::size()];
        integer_t i_gInp_ne_offset_arr[iVec::size()];
        integer_t i_gInp_sw_offset_arr[iVec::size()];
        integer_t i_gInp_se_offset_arr[iVec::size()];
        i_gInp_nw_offset.saved(i_gInp_nw_offset_arr);
        i_gInp_ne_offset.saved(i_gInp_ne_offset_arr);
        i_gInp_sw_offset.saved(i_gInp_sw_offset_arr);
        i_gInp_se_offset.saved(i_gInp_se_offset_arr);

        integer_t i_nw_mask_arr[iVec::size()];
        integer_t i_ne_mask_arr[iVec::size()];
        integer_t i_sw_mask_arr[iVec::size()];
        integer_t i_se_mask_arr[iVec::size()];
        nw_mask.saved(i_nw_mask_arr);
        ne_mask.saved(i_ne_mask_arr);
        sw_mask.saved(i_sw_mask_arr);
        se_mask.saved(i_se_mask_arr);

        T gInp_corner_arr[Vec::size()];

        auto gx = Vec(0), gy = Vec(0);
        for (int64_t c = 0; c < C; ++c) {
            auto inp_slice_C_ptr = inp_slice[c].data();
            auto gInp_slice_C_ptr = gInp_slice[c].data();
            auto gOut = Vec::readu(gOut_slice[c].data() + offset, len);

            (nw * gOut).saved(gInp_corner_arr);
            mask_scatter_add(gInp_corner_arr, gInp_slice_C_ptr, i_gInp_nw_offset_arr, i_nw_mask_arr, len);
            (ne * gOut).saved(gInp_corner_arr);
            mask_scatter_add(gInp_corner_arr, gInp_slice_C_ptr, i_gInp_ne_offset_arr, i_ne_mask_arr, len);
            (sw * gOut).saved(gInp_corner_arr);
            mask_scatter_add(gInp_corner_arr, gInp_slice_C_ptr, i_gInp_sw_offset_arr, i_sw_mask_arr, len);
            (se * gOut).saved(gInp_corner_arr);
            mask_scatter_add(gInp_corner_arr, gInp_slice_C_ptr, i_gInp_se_offset_arr, i_se_mask_arr, len);
            Vec nw_mask_copy = nw_mask;
            Vec ne_mask_copy = ne_mask;
            Vec sw_mask_copy = sw_mask;
            Vec se_mask_copy = se_mask;
            auto nw_val = mask_gather<sizeof(T)>(Vec(0), inp_slice_C_ptr, i_nw_offset, nw_mask_copy);
            auto ne_val = mask_gather<sizeof(T)>(Vec(0), inp_slice_C_ptr, i_ne_offset, ne_mask_copy);
            auto sw_val = mask_gather<sizeof(T)>(Vec(0), inp_slice_C_ptr, i_sw_offset, sw_mask_copy);
            auto se_val = mask_gather<sizeof(T)>(Vec(0), inp_slice_C_ptr, i_se_offset, se_mask_copy);

            gx = gx + ((ne_val - nw_val) * s + (se_val - sw_val) * n) * gOut;
            gy = gy + ((sw_val - nw_val) * e + (se_val - ne_val) * w) * gOut;
        }
        gx = gx * gx_mult_vec;
        gy = gy * gy_mult_vec;
        constexpr int64_t step = Vec::size();
        auto interleaved_gGrid = interleave2(gx, gy);
        auto gGrid_ptr = gGrid_slice[0].data() + offset * 2;
        const int64_t kLong2 = 2;
        std::get<0>(interleaved_gGrid).saved(gGrid_ptr, std::min(len * kLong2, step));
        std::get<1>(interleaved_gGrid).saved(gGrid_ptr + step, std::max(static_cast<int64_t>(0), len * kLong2 - step));
    }
};

template <typename T, GridPadding padding, bool align_corners>
struct ApplyGridSample<T, INPUT_NUM2, GridInterp::Nearest, padding, align_corners> {
    using Vec = Vecbit<T>;
    using integer_t = int_same_size_t<T>;
    using iVec = Vecbit<integer_t>;

    const int64_t inp_Hval;
    const int64_t inp_Wval;
    const int64_t inp_sH;
    const int64_t inp_sW;
    const int64_t C;
    const int64_t inp_sC;
    const Position<T, padding, align_corners> compute_H;
    const Position<T, padding, align_corners> compute_W;
    const bool must_in_bound = padding != GridPadding::Zeros;

    ApplyGridSample(const TensorAcc<T, 4>& input)
        : inp_Hval(input.size(INPUT_NUM2)),
          inp_Wval(input.size(INPUT_NUM3)),
          inp_sH(input.stride(2)),
          inp_sW(input.stride(3)),
          C(input.size(1)),
          inp_sC(input.stride(1)),
          compute_H(input.size(2)),
          compute_W(input.size(3))
    {}

    inline void backward(TensorAcc<T, 3>& gInp_slice, TensorAcc<T, 3>& gGrid_slice, const TensorAcc<T, 3>& gOut_slice,
                         const TensorAcc<T, 3>& inp_slice, int64_t offset, const Vec& grid_x, const Vec& grid_y,
                         int64_t len) const
    {
        auto x = compute_W.apply(grid_x);
        auto y = compute_H.apply(grid_y);

        auto x_nearest = x.round();
        auto y_nearest = y.round();

        auto i_x_nearest = convert_to_int_of_same_size<T>(x_nearest);
        auto i_y_nearest = convert_to_int_of_same_size<T>(y_nearest);

        auto i_mask = must_in_bound ? iVec(-1) :
                                      (i_x_nearest > iVec(-1)) & (i_x_nearest < iVec(inp_Wval)) &
                                          (i_y_nearest > iVec(-1)) & (i_y_nearest < iVec(inp_Hval));

        auto i_gInp_offset = i_y_nearest * iVec(inp_Wval) + i_x_nearest; // gInp is contiguous

        integer_t mask_arr[iVec::size()];
        i_mask.saved(mask_arr);
        integer_t gInp_offset_arr[iVec::size()];
        i_gInp_offset.saved(gInp_offset_arr);

        for (int64_t c = 0; c < C; ++c) {
            mask_scatter_add(gOut_slice[c].data() + offset, gInp_slice[c].data(), gInp_offset_arr, mask_arr, len);
        }
        auto gGrid_ptr = gGrid_slice[0].data() + offset * 2;
        if (memset_s(gGrid_ptr, sizeof(T) * len * INPUT_NUM2, 0, sizeof(T) * len * INPUT_NUM2) != EOK) {
            KERNEL_LOG_ERROR("Nearest backward memset_s dgrid failed.");
        }
    }
};

template <typename T, typename ApplyFn>
inline void grid_sample_2d_grid_slice_iterator(const TensorAcc<T, 3>& g_piece, const ApplyFn& apply_fn)
{
    int64_t out_H = g_piece.size(0);
    int64_t out_W = g_piece.size(1);
    int64_t g_sH = g_piece.stride(0);
    int64_t g_sW = g_piece.stride(1);
    int64_t g_sCoor = g_piece.stride(2);
    auto g_ptr = g_piece.data();

    using Vec = Vecbit<T>;
    using iVec = Vecbit<int_same_size_t<T>>;
    constexpr int64_t step = Vec::size();

    if (geometry_is_contiguous({out_H, out_W, 2}, {g_sH, g_sW, g_sCoor})) {
        auto total_size = out_H * out_W;
        for (int64_t spatial_offset = 0; spatial_offset < total_size; spatial_offset += step) {
            auto g_offset = spatial_offset * 2;
            auto len = std::min(step, total_size - spatial_offset);
            auto vec1 = Vec::readu(g_ptr + g_offset, std::min(step, len * 2));
            auto vec2 = Vec::readu(g_ptr + g_offset + step, std::max(static_cast<int64_t>(0), len * 2 - step));
            auto vec_xy_pair = deinterleave2(vec1, vec2);
            auto x = std::get<0>(vec_xy_pair);
            auto y = std::get<1>(vec_xy_pair);
            if (len < step) {
                x = Vec::set(Vec(0), x, len);
                y = Vec::set(Vec(0), y, len);
            }
            apply_fn(x, y, spatial_offset, len);
        }
    } else if (g_sW == 1 || out_W == 1) {
        auto line_fn = [&](const T* g_ptr_x, const T* g_ptr_y, int64_t out_base_offset, int64_t total_size) {
            for (int64_t i = 0; i < total_size; i += step) {
                auto len = std::min(step, total_size - i);
                auto xx = Vec::readu(g_ptr_x + i, len);
                auto yy = Vec::readu(g_ptr_y + i, len);
                if (len < step) {
                    xx = Vec::set(Vec(0), xx, len);
                    yy = Vec::set(Vec(0), yy, len);
                }
                apply_fn(xx, yy, out_base_offset + i, len);
            }
        };
        if (geometry_is_contiguous({out_H, out_W}, {g_sH, g_sW})) {
            line_fn(g_ptr, g_ptr + g_sCoor, 0, out_H * out_W);
        } else {
            auto g_ptr_NH = g_ptr;
            for (int64_t h = 0; h < out_H; h++) {
                line_fn(g_ptr_NH, g_ptr_NH + g_sCoor, h * out_W, out_W);
                g_ptr_NH += g_sH;
            }
        }
    } else {
        auto spatial_offset = 0;
        auto i_offsets_delta = iVec(g_sW * step);
        for (int64_t h = 0; h < out_H; h++) {
            auto g_ptr_x = g_ptr + h * g_sH;
            auto g_ptr_y = g_ptr_x + g_sCoor;
            auto i_offsets = iVec::arange(0, g_sW);
            for (int64_t w = 0; w < out_W; w += step) {
                auto len = std::min(step, out_W - w);
                i_offsets = (len < step) ? iVec::set(iVec(0), i_offsets, len) : i_offsets;
                apply_fn(gather<sizeof(T)>(g_ptr_x, i_offsets), gather<sizeof(T)>(g_ptr_y, i_offsets), spatial_offset,
                         len);

                i_offsets = i_offsets + i_offsets_delta;
                spatial_offset += len;
            }
        }
    }
};
} // namespace aicpu
#endif
