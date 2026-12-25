// "The score of a key does not depend on its place in a tile", for tests/test_v41_draft_tree.py: the real head reduction of
// v41_index_score_compute.cpp (index_score::reduce_heads, the only code for the SFPU between the product K x Q and the writer of the scores) on a
// model of the SFPU that has its lanes.
//
// The lanes of Blackhole's SFPU, as the comments of the kernel state them: vector v of a 32x32 FP32 DST tile covers face v/8, its 4-row
// group (v%8)/2 and the even (v even) or odd columns; lane L is row 4*((v%8)/2)+L/8 of the face and column 2*(L%8)+(v%2). subvec_shflror1
// rotates right by one lane inside each group of eight lanes (one row). FP32 products and sums are IEEE single, lane by lane: no lane reads
// another one except through the shuffles modelled here. The product K x Q before it is the FPU's: every output element takes the same way
// for every row, so the [head] row of a key depends on its own row of K only.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

#define TRISC_MATH 1
#define sfpi_inline inline
#define MATH(x) x
#define RAPIDTT_SCORE_ROWS 2
#define RAPIDTT_SCORE_PANELS 1
#define RAPIDTT_SCORE_FP32 0
#define RAPIDTT_SCORE_PACKED 1
#define RAPIDTT_KVFMT 1
#define RAPIDTT_EXACT_Q 1

float dst[16][1024];   // 16 FP32 DST tiles, element (face f, row r, col c) at f*256 + r*16 + c

namespace sfpi {
enum class DataLayout { F32, I32 };
struct vFloat {
    float lane[32];
    vFloat() { std::memset(lane, 0, sizeof lane); }
    vFloat(float x) { for (auto& v : lane) v = x; }
};
inline vFloat operator*(const vFloat& a, const vFloat& b) {
    vFloat o;
    for (int i = 0; i < 32; ++i) o.lane[i] = a.lane[i]*b.lane[i];
    return o;
}
inline vFloat operator*(const vFloat& a, float b) { return a*vFloat(b); }
inline vFloat operator+(const vFloat& a, const vFloat& b) {
    vFloat o;
    for (int i = 0; i < 32; ++i) o.lane[i] = a.lane[i]+b.lane[i];
    return o;
}
inline vFloat& operator+=(vFloat& a, const vFloat& b) { a = a+b; return a; }
inline vFloat operator-(const vFloat& a, const vFloat& b) {
    vFloat o;
    for (int i = 0; i < 32; ++i) o.lane[i] = a.lane[i]-b.lane[i];
    return o;
}
// split_pair (compiled, not used by the kv_formats EXACT_Q path) needs bit casts and a mask.
struct vUInt { uint32_t lane[32]; };
inline vUInt operator&(const vUInt& a, uint32_t m) {
    vUInt o;
    for (int i = 0; i < 32; ++i) o.lane[i] = a.lane[i] & m;
    return o;
}
template <class T, class F> inline T as(const F& x) {
    T o;
    static_assert(sizeof o.lane == sizeof x.lane);
    std::memcpy(o.lane, x.lane, sizeof o.lane);
    return o;
}
inline int element(int v, int lane) {
    const int tile = v/32, w = v%32, face = w/8, group = (w%8)/2, odd = w%2;
    return tile*1024+face*256+(4*group+lane/8)*16+2*(lane%8)+odd;
}
struct Ref {
    int v;
    template <DataLayout> Ref& mode() { return *this; }
    operator vFloat() const {
        vFloat o;
        for (int i = 0; i < 32; ++i) o.lane[i] = (&dst[0][0])[element(v, i)];
        return o;
    }
    Ref& operator=(const vFloat& x) {
        for (int i = 0; i < 32; ++i) (&dst[0][0])[element(v, i)] = x.lane[i];
        return *this;
    }
};
struct Dst { Ref operator[](int v) const { return Ref{v}; } };
inline Dst dst_reg;
inline vFloat subvec_shflror1(const vFloat& x) {
    vFloat o;
    for (int i = 0; i < 32; ++i) o.lane[i] = x.lane[(i/8)*8+(i%8+7)%8];
    return o;
}
}  // namespace sfpi

inline void _llk_math_eltwise_sfpu_start_(int) {}
inline void _llk_math_eltwise_sfpu_done_() {}
// The rest of the program (tile moves, matmul, pack, CBs) is compiled but never called here.
enum class SrcOrder { Normal, Reverse };
template <class T> T get_arg_val(int) { return 0; }
template <SrcOrder = SrcOrder::Normal> inline void compute_kernel_hw_startup(int, int, int = 0) {}
inline void copy_init(int) {}
inline void relu_tile_init() {}
inline void relu_tile(int) {}
inline void copy_tile(int, int, int) {}
inline void matmul_init(int, int, int) {}
inline void matmul_tiles(int, int, int, int, int) {}
inline void tile_regs_acquire() {}
inline void tile_regs_commit() {}
inline void tile_regs_wait() {}
inline void tile_regs_release() {}
inline void pack_tile(int, int) {}
inline void cb_wait_front(int, int) {}
inline void cb_pop_front(int, int) {}
inline void cb_reserve_back(int, int) {}
inline void cb_push_back(int, int) {}
inline uint32_t read_tile_value(int, int, int) { return 0; }
inline void reconfig_data_format_srca(int, int = 0) {}
inline void tilize_init(int, int, int) {}
inline void tilize_block(int, int, int, int = 0, int = 0) {}
inline void tilize_uninit(int, int) {}

#define kernel_main score_kernel_main
#include "v41_index_score_compute.cpp"
#undef kernel_main

extern "C" {
// a: [32 keys][32 heads] row-major products, g: [32] signed gates. out: the 32 key scores the writer takes
// (column 0 of faces 0 and 2, i.e. tile words 16*k and 512+16*(k-16)).
void tl_reduce(const float* a, const float* g, float* out) {
    std::memset(dst, 0, sizeof dst);
    for (int k = 0; k < 32; ++k)
        for (int h = 0; h < 32; ++h)
            dst[0][(k/16)*512+(h/16)*256+(k%16)*16+h%16] = a[k*32+h];
    // the gate tile: rows 0..3 of faces 0 and 1 (heads 0..15, 16..31) repeat the gates (v41_index_score_io reader)
    for (int r = 0; r < 4; ++r)
        for (int h = 0; h < 32; ++h)
            dst[2][(h/16)*256+r*16+h%16] = g[h];
    index_score::reduce_heads<0, 2>();
    for (int k = 0; k < 32; ++k) out[k] = dst[0][(k/16)*512+(k%16)*16];
}
}
