// Up to eight rows of FP32 times an FP32 matrix with many outputs (rapidtt/v41/sfpu_products.py). Every core reads its strips of the matrix, four outputs
// each, only once, and has all rows in its L1. Reading them again for every strip and every four rows takes four times the bytes.
//   NoC 0   the strips. The next ones are on their way while the core computes
//   NoC 1   core 0 reads the rows and sends them to all. Then every core writes its results
#include "nn_tell.hpp"
#include "mcast.hpp"  // one: core (0, 0)
#ifdef RAPIDTT_INDEX_FIRST
#include "v41_index_gate.hpp"
#endif

constexpr bool write = get_compile_time_arg_val(0);
constexpr uint32_t rows = VECTOR_ROWS, blocks = VECTOR_BLOCKS, cores = VECTOR_CORES, together = VECTOR_TOGETHER;
constexpr uint32_t face = 1024, tile = 4*face, strip = blocks*tile;
inline uint32_t arg(uint32_t i) { return get_common_arg_val<uint32_t>(i); }

// A tile has 256 inputs of four rows, one in each face.
inline void input(uint32_t x) {
    constexpr uint32_t pages = (rows+3)/4*blocks;
    cb_reserve_back(0, pages);
    const uint32_t to = get_write_ptr(0), waiting = get_semaphore(0), there = get_semaphore(1);
    if (nn::me() == 0) {
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t k = 0; k < blocks; ++k) {
                noc_async_read(nn::page(x, blocks*face, r, k*face), to+(r/4*blocks+k)*tile+r%4*face, face);
            }
        }
        noc_async_read_barrier();
        nn::until(nn::words(waiting), cores-1);
        mcast::write(to, nn::over(0, cores-1, to), pages*tile, cores-1);
        nn::tell_all(0, cores-1, there, 1, cores-1);
    } else {
        nn::raise(0, waiting);
        nn::until(nn::words(there), 1);
    }
    cb_push_back(0, pages);
}

inline void matrix(uint32_t w, uint32_t strips) {
    constexpr uint32_t ring = VECTOR_RING, ahead = ring > 1 ? ring-1 : 1;
    const uint32_t first = nn::me(), base = get_write_ptr(1), n = (strips-first+cores-1)/cores;
    for (uint32_t asked = 0, there = 0; there < n;) {
        if (asked < n && asked-there < ahead && cb_pages_reservable_at_back(1, (asked-there+1)*blocks)) {
            noc_async_read_set_trid(1+asked%ahead);
            const uint32_t to = base+asked%ring*strip, from = (first+asked*cores)*blocks;
            for (uint32_t k = 0; k < blocks; ++k) noc_async_read(nn::page(w, tile, from+k), to+k*tile, tile);
            ++asked;
        } else if (there < asked) {
            noc_async_read_barrier_with_trid(1+there%ahead);
            cb_push_back(1, blocks);
            ++there;
        }
    }
    noc_async_read_set_trid(0);
}

// A tile has the results of some strips: sum() in v41_sfpu_rows_compute.cpp says where. The four of a strip and row are in four lines. VECTOR_PITCH, VECTOR_FIRST: bytes
// of a page of the results, and where in it those of this program begin.
inline void results(uint32_t y, uint32_t strips) {
    for (uint32_t i = nn::me(); i < strips;) {
        cb_wait_front(16, 1);
        invalidate_l1_cache();
        const uint32_t from = get_read_ptr(16);
        for (uint32_t s = 0; s < together && i < strips; ++s, i += cores) {
            for (uint32_t r = 0; r < rows; ++r) {
                const uint32_t lines = from+r%4*face+r/4*256+s%2*512, at = lines+s/2*32;
                for (uint32_t o = 0; o < 4; ++o) {
                    reinterpret_cast<volatile uint32_t*>(at)[o] = reinterpret_cast<volatile uint32_t*>(lines)[o*16+6+s/2];
                }
                nn::settle(at+12);
                noc_async_write(at, nn::page(y, VECTOR_PITCH, r, VECTOR_FIRST+i*16), 16);
            }
        }
        noc_async_write_barrier();
        cb_pop_front(16, 1);
    }
}

void kernel_main() {
#ifdef RAPIDTT_INDEX_FIRST
    constexpr auto args = TensorAccessorArgs<1>();
    if (!index_query_live<write>(TensorAccessor(args, arg(4), 1024), rows)) return;
#endif
    const uint32_t strips = arg(0);
    if constexpr (write) {
        input(arg(1));
        results(arg(3), strips);
    } else {
        matrix(arg(2), strips);
    }
}
