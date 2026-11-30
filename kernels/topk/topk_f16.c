/*
 * Top-k over FP16 on RKNRV cores (rv32imfv_zicsr_zvfh, -mcpu=H1).
 *
 * Only vector instructions that Rockchip's own kernel, RCCL and common libraries use: a first version with vcpop.m,
 * vfirst.m, mask logic, unsigned compares and an integer max reduction failed on the chip. So values are compared
 * as FP16 against broadcast vectors (vmflt.vv / vmfeq.vv; -0 equals +0), counts are masked vadd.vi into per-lane
 * counters summed by one vredsum, maxima are a lane-wise vfmax and vfredmax, and the first lane of a mask comes
 * from vfredmax over a table of -j. No scratch memory, and one scalar load in all.
 *
 * rknrv_topk_argmax_f16 first takes the score's first maximum and keeps it when fewer than k ranks exceed its rank
 * (one counting pass: element i is in the top k exactly when that count is below k, ties at the threshold kept).
 * Otherwise it binary-searches the threshold above that rank (stopping where exactly k ranks pass) and takes the
 * maximum over the eligible scores. Measured on an RK1828 core, n = 2048: about 6 us per pass over the values;
 * rknrv_topk_argmax_f16 16 us when the score's maximum is in the top k, about 90 us otherwise; rknrv_topk_kth_f16
 * about 90 us.
 *
 * Single-core programs only. In an 8-core program (NpuNumberPerVrv 8: the cores share one vector unit) a call from
 * core 0 never completed and the card needed a reset, as did an LMUL-4 build without register spills; short integer
 * loops and single-register FP16 loops did run there. Rockchip's toolkit itself calls no vector library kernel
 * inside its multi-core programs.
 */
#include <stdint.h>
#include <riscv_vector.h>

#ifndef __riscv_vsetvl_e16m8   /* riscv_vector.h's macros, absent when the headers arrive preprocessed (RKNRV sources) */
#define __riscv_vsetvl_e16m8(avl) __builtin_rvv_vsetvli((size_t)(avl), 1, 3)
#define __riscv_vsetvlmax_e16m8() __builtin_rvv_vsetvlimax(1, 3)
#endif

#define TOPK_NINF 0xfc00   /* FP16 -inf */
#define TOPK_QNAN 0x7e00   /* FP16 NaN: compares false */
#define TOPK_KEY_NINF (-31745)   /* topk_key(-inf) */

/* FP16 -j for lane j (+0 for lane 0): the first lane of a mask is -(the largest -j over its lanes) */
static const uint16_t topk_neg_lane[256] __attribute__((aligned(64))) = {
    0x0000, 0xbc00, 0xc000, 0xc200, 0xc400, 0xc500, 0xc600, 0xc700, 0xc800, 0xc880, 0xc900, 0xc980,
    0xca00, 0xca80, 0xcb00, 0xcb80, 0xcc00, 0xcc40, 0xcc80, 0xccc0, 0xcd00, 0xcd40, 0xcd80, 0xcdc0,
    0xce00, 0xce40, 0xce80, 0xcec0, 0xcf00, 0xcf40, 0xcf80, 0xcfc0, 0xd000, 0xd020, 0xd040, 0xd060,
    0xd080, 0xd0a0, 0xd0c0, 0xd0e0, 0xd100, 0xd120, 0xd140, 0xd160, 0xd180, 0xd1a0, 0xd1c0, 0xd1e0,
    0xd200, 0xd220, 0xd240, 0xd260, 0xd280, 0xd2a0, 0xd2c0, 0xd2e0, 0xd300, 0xd320, 0xd340, 0xd360,
    0xd380, 0xd3a0, 0xd3c0, 0xd3e0, 0xd400, 0xd410, 0xd420, 0xd430, 0xd440, 0xd450, 0xd460, 0xd470,
    0xd480, 0xd490, 0xd4a0, 0xd4b0, 0xd4c0, 0xd4d0, 0xd4e0, 0xd4f0, 0xd500, 0xd510, 0xd520, 0xd530,
    0xd540, 0xd550, 0xd560, 0xd570, 0xd580, 0xd590, 0xd5a0, 0xd5b0, 0xd5c0, 0xd5d0, 0xd5e0, 0xd5f0,
    0xd600, 0xd610, 0xd620, 0xd630, 0xd640, 0xd650, 0xd660, 0xd670, 0xd680, 0xd690, 0xd6a0, 0xd6b0,
    0xd6c0, 0xd6d0, 0xd6e0, 0xd6f0, 0xd700, 0xd710, 0xd720, 0xd730, 0xd740, 0xd750, 0xd760, 0xd770,
    0xd780, 0xd790, 0xd7a0, 0xd7b0, 0xd7c0, 0xd7d0, 0xd7e0, 0xd7f0, 0xd800, 0xd808, 0xd810, 0xd818,
    0xd820, 0xd828, 0xd830, 0xd838, 0xd840, 0xd848, 0xd850, 0xd858, 0xd860, 0xd868, 0xd870, 0xd878,
    0xd880, 0xd888, 0xd890, 0xd898, 0xd8a0, 0xd8a8, 0xd8b0, 0xd8b8, 0xd8c0, 0xd8c8, 0xd8d0, 0xd8d8,
    0xd8e0, 0xd8e8, 0xd8f0, 0xd8f8, 0xd900, 0xd908, 0xd910, 0xd918, 0xd920, 0xd928, 0xd930, 0xd938,
    0xd940, 0xd948, 0xd950, 0xd958, 0xd960, 0xd968, 0xd970, 0xd978, 0xd980, 0xd988, 0xd990, 0xd998,
    0xd9a0, 0xd9a8, 0xd9b0, 0xd9b8, 0xd9c0, 0xd9c8, 0xd9d0, 0xd9d8, 0xd9e0, 0xd9e8, 0xd9f0, 0xd9f8,
    0xda00, 0xda08, 0xda10, 0xda18, 0xda20, 0xda28, 0xda30, 0xda38, 0xda40, 0xda48, 0xda50, 0xda58,
    0xda60, 0xda68, 0xda70, 0xda78, 0xda80, 0xda88, 0xda90, 0xda98, 0xdaa0, 0xdaa8, 0xdab0, 0xdab8,
    0xdac0, 0xdac8, 0xdad0, 0xdad8, 0xdae0, 0xdae8, 0xdaf0, 0xdaf8, 0xdb00, 0xdb08, 0xdb10, 0xdb18,
    0xdb20, 0xdb28, 0xdb30, 0xdb38, 0xdb40, 0xdb48, 0xdb50, 0xdb58, 0xdb60, 0xdb68, 0xdb70, 0xdb78,
    0xdb80, 0xdb88, 0xdb90, 0xdb98, 0xdba0, 0xdba8, 0xdbb0, 0xdbb8, 0xdbc0, 0xdbc8, 0xdbd0, 0xdbd8,
    0xdbe0, 0xdbe8, 0xdbf0, 0xdbf8,
};

/* order-preserving integer key of FP16 bits (-0 and +0 both 0) and back */
static inline int32_t topk_key(uint16_t b)
{
    int32_t x = (int16_t)(b & 0x8000 ? b ^ 0x7fff : b);
    return x == -1 ? 0 : x;
}

static inline uint16_t topk_bits(int32_t key)
{
    return key >= 0 ? (uint16_t)key : (uint16_t)(key ^ 0x7fff);
}

static int topk_int_of_f16(uint16_t h)   /* integer value of the FP16 bits of an integer 0..2048 */
{
    int e = (h >> 10) & 0x1f;
    uint32_t m = (h & 0x3ff) | 0x400;
    return e == 0 ? 0 : (e >= 25 ? (int)(m << (e - 25)) : (int)(m >> (25 - e)));
}

static inline vfloat16m8_t topk_bcast(uint16_t b, size_t vl)
{
    return __riscv_vreinterpret_v_i16m8_f16m8(__riscv_vmv_v_x_i16m8((int16_t)b, vl));
}

static inline vfloat16m8_t topk_load(const uint16_t *p, size_t vl)
{
    return __riscv_vreinterpret_v_i16m8_f16m8(__riscv_vle16_v_i16m8((const int16_t *)p, vl));
}

static inline vfloat16m8_t topk_merge(vfloat16m8_t v, uint16_t b, vbool2_t m, size_t vl)   /* m ? b : v */
{
    return __riscv_vreinterpret_v_i16m8_f16m8(__riscv_vmerge_vvm_i16m8(
        __riscv_vreinterpret_v_f16m8_i16m8(v), __riscv_vmv_v_x_i16m8((int16_t)b, vl), m, vl));
}

static inline vfloat16m8_t topk_select(vbool2_t m, vfloat16m8_t a, vfloat16m8_t b, size_t vl)   /* m ? a : b */
{
    return __riscv_vreinterpret_v_i16m8_f16m8(__riscv_vmerge_vvm_i16m8(
        __riscv_vreinterpret_v_f16m8_i16m8(b), __riscv_vreinterpret_v_f16m8_i16m8(a), m, vl));
}

static inline uint16_t topk_redmax(vfloat16m8_t v, size_t vl)
{
    vfloat16m1_t r = __riscv_vfredmax_vs_f16m8_f16m1(
        v, __riscv_vreinterpret_v_i16m1_f16m1(__riscv_vmv_s_x_i16m1((int16_t)TOPK_NINF, 1)), vl);
    return (uint16_t)__riscv_vmv_x_s_i16m1_i16(__riscv_vreinterpret_v_f16m1_i16m1(r));
}

/* how many of x[0..n) are below v (above v when gt) */
static int topk_count(const uint16_t *x, int n, uint16_t v, int gt)
{
    size_t vlmax = __riscv_vsetvlmax_e16m8();
    vint16m8_t acc = __riscv_vmv_v_x_i16m8(0, vlmax);   /* per-lane counts, <= n / vlmax each */
    vfloat16m8_t vv = topk_bcast(v, vlmax);
    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e16m8(n - i);
        vfloat16m8_t xv = topk_load(x + i, vl);
        vbool2_t m = gt ? __riscv_vmflt_vv_f16m8_b2(vv, xv, vl) : __riscv_vmflt_vv_f16m8_b2(xv, vv, vl);
        acc = __riscv_vadd_vx_i16m8_tumu(m, acc, acc, 1, vl);   /* masked vadd.vi */
        i += vl;
    }
    vint16m1_t s = __riscv_vredsum_vs_i16m8_i16m1(acc, __riscv_vmv_s_x_i16m1(0, 1), vlmax);
    return (uint16_t)__riscv_vmv_x_s_i16m1_i16(s);
}

/* the maximum of x over the i with rank[i] >= t (every i when rank is 0) */
static uint16_t topk_max(const uint16_t *x, const uint16_t *rank, uint16_t t, int n)
{
    size_t vlmax = __riscv_vsetvlmax_e16m8();
    vfloat16m8_t mx = topk_bcast(TOPK_NINF, vlmax), tv = topk_bcast(t, vlmax);
    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e16m8(n - i);
        vfloat16m8_t xv = topk_load(x + i, vl);
        if (rank)
            xv = topk_merge(xv, TOPK_NINF, __riscv_vmflt_vv_f16m8_b2(topk_load(rank + i, vl), tv, vl), vl);
        mx = __riscv_vfmax_vv_f16m8_tu(mx, mx, xv, vl);
        i += vl;
    }
    return topk_redmax(mx, vlmax);
}

/* the first i with x[i] == m and rank[i] >= t (any rank when rank is 0), or -1 */
static int32_t topk_first(const uint16_t *x, const uint16_t *rank, uint16_t t, uint16_t m, int n)
{
    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e16m8(n - i < 256 ? n - i : 256);
        vfloat16m8_t xv = topk_load(x + i, vl);
        if (rank)   /* NaN never equals m, -inf included */
            xv = topk_merge(xv, TOPK_QNAN, __riscv_vmflt_vv_f16m8_b2(topk_load(rank + i, vl), topk_bcast(t, vl), vl), vl);
        vbool2_t hit = __riscv_vmfeq_vv_f16m8_b2(xv, topk_bcast(m, vl), vl);
        uint16_t b = topk_redmax(topk_select(hit, topk_load(topk_neg_lane, vl), topk_bcast(TOPK_NINF, vl), vl), vl);
        if (b != TOPK_NINF)
            return i + topk_int_of_f16(b & 0x7fff);
        i += vl;
    }
    return -1;
}

/* the largest key in [lo, hi] with at least k of x[0..n) >= its value (count(lo) >= k on entry); with exact == 0
 * the search may stop at a key where exactly k pass, which selects the same elements */
static int32_t topk_search(const uint16_t *x, int n, int k, int32_t lo, int32_t hi, int exact)
{
    while (lo < hi) {
        int32_t mid = lo + (hi - lo + 1) / 2;
        int c = n - topk_count(x, n, topk_bits(mid), 0);
        if (c >= k)
            lo = mid;
        else
            hi = mid - 1;
        if (c == k && !exact)
            break;
    }
    return lo;
}

static int topk_clamp(int k, int n)
{
    return k < 1 ? 1 : (k > n ? n : k);
}

uint16_t rknrv_topk_kth_f16(const uint16_t *x, int n, int k)
{
    k = topk_clamp(k, n);
    int32_t hi = topk_key(topk_max(x, 0, 0, n));
    return topk_bits(topk_search(x, n, k, TOPK_KEY_NINF, hi, 1));
}

int32_t rknrv_topk_argmax_f16(const uint16_t *rank, const uint16_t *score, int n, int k)
{
    k = topk_clamp(k, n);
    int32_t i = topk_first(score, 0, 0, topk_max(score, 0, 0, n), n);
    if (i < 0)
        return -1;   /* only with NaNs */
    uint16_t ri = ((const volatile uint16_t *)rank)[i];
    if (topk_count(rank, n, ri, 1) < k)
        return i;   /* fewer than k ranks above rank[i]: in the top k */
    /* the threshold lies above rank[i]: count(next key) = count(> rank[i]) >= k */
    int32_t t = topk_search(rank, n, k, topk_key(ri) + 1, topk_key(topk_max(rank, 0, 0, n)), 0);
    uint16_t tb = topk_bits(t);
    return topk_first(score, rank, tb, topk_max(score, rank, tb, n), n);
}
