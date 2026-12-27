#include <algorithm>
#include <cstdint>
#include <cstring>
#if defined(__x86_64__)
#include <immintrin.h>
#else
#include "avx2neon_min.h"   // AVX2/SSE shim for other hosts (aarch64 NEON)
#endif
#include <vector>

// What the encoder of images (rapidtt/vision.py) sends to the cards: for each patch, in the order in which they lie there, its pixels and its
// place, in BF16. Patch i is in row[i] and column[i] of the image, and its numbers are row first+i of the result. Patches that no image has
// are zeros.
//
// rapid_patches and rapid_places give rows, for DeepSeek V4.1, where the cards make tiles of them. rapid_pixels and rapid_turns give tiles as the cards
// have them: four faces of 16x16 numbers. So a patch comes in pieces of 16 numbers, two for each tile, and an image without copies on the way.

namespace {
constexpr int64_t part = 256;                           // patches for a thread at least: 0.1 ms
constexpr int most = 4;                                 // threads

template<typename Patch>
void every(int64_t first, int64_t n, int64_t size, int64_t width, uint16_t* out, Patch patch) {
    const int64_t end = first+n;
    std::fill(out, out+first*width, 0);
    std::fill(out+end*width, out+size*width, 0);
    #pragma omp parallel for schedule(static) num_threads(int(std::clamp<int64_t>(n/part, 1, most)))
    for (int64_t i = 0; i < n; ++i) patch(i, out+(first+i)*width);
}

// The red of a patch in reading order, its green, its blue.
template<typename Pixel, typename Number>
void colors(const Pixel* at, int64_t line, int64_t side, uint16_t* out, Number number) {
    for (int64_t y = 0; y < side; ++y, at += line)
        for (int64_t x = 0; x < side; ++x)
            for (int64_t c = 0; c < 3; ++c) out[(c*side+y)*side+x] = number(at[3*x+c]);
}

// The numbers of patch i, 16 at a time: write(i, piece, to), for all pieces.
constexpr int64_t half = 16, face = half*half, tile = 32;
template<typename Piece>
void every_piece(int64_t first, int64_t n, int64_t size, int64_t pieces, uint16_t* out, Piece write) {
    const auto at = [=](int64_t row, int64_t piece) {
        return out+((row/tile*(pieces/2)+piece/2)*4+row%tile/half*2+piece%2)*face+row%half*half;
    };
    for (int64_t row = 0; row < size; ++row) {
        if (row == first) row += n;
        for (int64_t piece = 0; piece < pieces && row < size; ++piece) std::fill_n(at(row, piece), half, 0);
    }
    #pragma omp parallel for schedule(static) num_threads(int(std::clamp<int64_t>(n/part, 1, most)))
    for (int64_t i = 0; i < n; ++i)
        for (int64_t piece = 0; piece < pieces; ++piece) write(i, piece, at(first+i, piece));
}

// Eight numbers from 0 to 255 as BF16 bits of the value from -1 to 1, the nearest one, halves to the even one.
__m256i level(__m128i eight) {
    __m256 x = _mm256_div_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(eight)), _mm256_set1_ps(255));
    x = _mm256_sub_ps(x, _mm256_set1_ps(.5f)), x = _mm256_add_ps(x, x);                 // step by step as the releases, or some are the next number
    const __m256i u = _mm256_castps_si256(x), odd = _mm256_and_si256(_mm256_srli_epi32(u, 16), _mm256_set1_epi32(1));
    return _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(u, _mm256_set1_epi32(0x7fff)), odd), 16);
}
void piece(const uint8_t* from, uint16_t* to) {
    const __m128i x = _mm_loadu_si128(reinterpret_cast<const __m128i*>(from));
    const __m256i both = _mm256_packus_epi32(level(x), level(_mm_srli_si128(x, 8)));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(to), _mm256_permute4x64_epi64(both, 0xd8));
}
void piece(const uint16_t* from, uint16_t* to) { std::copy_n(from, half, to); }

template<typename Pixel>
void pixel_tiles(const Pixel* pixels, int64_t columns, int64_t side, const int64_t* row, const int64_t* column, int64_t first, int64_t n, int64_t size,
                 uint16_t* out) {
    const int64_t numbers = 3*side, line = numbers*columns, across = (numbers+half-1)/half, rest = numbers%half;
    every_piece(first, n, size, side*across, out, [=](int64_t i, int64_t p, uint16_t* to) {
        const Pixel* from = pixels+(row[i]*side+p/across)*line+column[i]*numbers+p%across*half;
        if (rest && p%across == across-1) {                 // the pixels behind it belong to others, or are not there
            Pixel some[half] = {};
            std::copy_n(from, rest, some);
            piece(some, to);
            std::fill(to+rest, to+half, 0);
        } else {
            piece(from, to);
        }
    });
}
} // namespace

// pixels: those of all rows and `columns` columns of patches with `side` pixels on a side, [height, width, 3], in BF16. With levels they are
// numbers from 0 to 255, and levels has their values. out: [size, width], zeros behind the 3*side*side numbers of a patch.
extern "C" int rapid_patches(const void* pixels, const uint16_t* levels, int64_t columns, int64_t side, const int64_t* row,
                             const int64_t* column, int64_t first, int64_t n, int64_t size, int64_t width, uint16_t* out) {
    const int64_t numbers = 3*side*side, line = 3*side*columns;
    if (!pixels || !row || !column || !out || side < 1 || first < 0 || n < 0 || first+n > size || width < numbers) return -1;
    every(first, n, size, width, out, [&](int64_t i, uint16_t* to) {
        const int64_t at = row[i]*side*line+column[i]*side*3;
        if (levels) colors(static_cast<const uint8_t*>(pixels)+at, line, side, to, [&](uint8_t v) { return levels[v]; });
        else colors(static_cast<const uint16_t*>(pixels)+at, line, side, to, [](uint16_t v) { return v; });
        std::fill(to+numbers, to+width, 0);
    });
    return 0;
}

// out: [size, width], the row of `down` for the row of the patch together with that of `across` for its column: where one of the two has
// numbers, the other one has zeros.
extern "C" int rapid_places(const uint16_t* down, const uint16_t* across, const int64_t* row, const int64_t* column, int64_t first, int64_t n,
                            int64_t size, int64_t width, uint16_t* out) {
    if (!down || !across || !row || !column || !out || first < 0 || n < 0 || first+n > size || width < 1) return -1;
    every(first, n, size, width, out, [&](int64_t i, uint16_t* to) {
        const uint16_t *a = down+row[i]*width, *b = across+column[i]*width;
        for (int64_t k = 0; k < width; ++k) to[k] = a[k] | b[k];
    });
    return 0;
}

// The same in tiles, line by line, the three colors of a pixel beside each other, and zeros behind a line up to a whole piece. bytes: of a number, 2:
// BF16, 1: from 0 to 255. out: the tiles of `size` rows, a multiple of 32.
extern "C" int rapid_pixels(const void* pixels, int64_t bytes, int64_t columns, int64_t side, const int64_t* row, const int64_t* column, int64_t first,
                            int64_t n, int64_t size, uint16_t* out) {
    if (!pixels || !row || !column || !out || side < 1 || side*((3*side+half-1)/half)%2 || first < 0 || n < 0 || first+n > size || size%tile) return -1;
    if (bytes == 1) pixel_tiles(static_cast<const uint8_t*>(pixels), columns, side, row, column, first, n, size, out);
    else if (bytes == 2) pixel_tiles(static_cast<const uint16_t*>(pixels), columns, side, row, column, first, n, size, out);
    else return -1;
    return 0;
}

// rapid_places in tiles. width: a multiple of 32.
extern "C" int rapid_turns(const uint16_t* down, const uint16_t* across, const int64_t* row, const int64_t* column, int64_t first, int64_t n,
                           int64_t size, int64_t width, uint16_t* out) {
    if (!down || !across || !row || !column || !out || first < 0 || n < 0 || first+n > size || size%tile || width < tile || width%tile) return -1;
    every_piece(first, n, size, width/half, out, [=](int64_t i, int64_t p, uint16_t* to) {
        const uint16_t *a = down+row[i]*width+p*half, *b = across+column[i]*width+p*half;
        for (int64_t k = 0; k < half; ++k) to[k] = a[k] | b[k];
    });
    return 0;
}

// And what comes back, in reading order: row i of out is row index[i] of `from`, which has `rows` rows of `width` numbers.
extern "C" int rapid_tokens(const uint16_t* from, int64_t rows, const int64_t* index, int64_t n, int64_t width, uint16_t* out) {
    if (!from || !index || !out || width < 1 || std::any_of(index, index+n, [&](int64_t i) { return i < 0 || i >= rows; })) return -1;
    #pragma omp parallel for schedule(static) num_threads(int(std::clamp<int64_t>(n*width >> 18, 1, most)))
    for (int64_t i = 0; i < n; ++i) std::copy_n(from+index[i]*width, width, out+i*width);
    return 0;
}

// Which rows of which heads every core of the attention computes, and from where it has their keys and values (rapidtt/nn/patches.py, Attend). Its
// kernel nn_patch_attend_rows.cpp reads the words.
//
// The rows of all heads stand one behind the other, and each core gets the next ones, as many as are a fair share of the work. So a core can have the
// last rows of a head, or of a window, and the first ones of the next. If a core has more rows than there is room for, all cores take them in as many
// passes. In a pass the first core with rows of a head and a window reads their keys from GDDR, and the others take them from core to core, block by
// block: core i of them from core (i-1)/2. From one L1 to five or six others the keys took longer than the FPU needs for the rows that a card of four
// has. The first core begins every round of blocks with these keys. Those between it and the last one have no others. So no two cores wait for
// each other, and as the shares are alike, all want a block at about the same time.
namespace {
struct Window { int64_t first, rows, keys, zero; const int64_t* ranges; int64_t count; };
struct Piece { int64_t head, window, first, rows; };

constexpr int64_t none = 0xffffffff;
constexpr int64_t again = 8, across = 16;               // work that is as much as so many keys: the end of a row, and one more piece of a core
int64_t work(const Window& w) { return (w.keys+3)/4*4+again; }

// Where tile 0 of the keys comes among those of a window: first all of the first range, then a block of each other one in turn.
int64_t zero_of(const Window& w, int64_t block) {
    int64_t before = 0;
    const auto range = [&](int64_t r, int64_t k) { return w.ranges[4*r+k]; };
    if (range(0, 1) == 0) return 0;
    before = range(0, 2)-range(0, 1);
    for (int64_t r = 1; r < w.count; ++r) {             // it is the first tile of its range, so only the first blocks count
        if (range(r, 1) == 0) return before;
        before += std::min(block, range(r, 2)-range(r, 1));
    }
    return none;
}

// Pieces for each core with no more work than `limit`. Returns whether that is enough for all rows.
bool share(const std::vector<Window>& windows, int64_t heads, int64_t cores, int64_t limit, std::vector<std::vector<Piece>>* out) {
    int64_t core = 0, used = 0, pieces = 0;
    for (int64_t h = 0; h < heads; ++h) {
        for (int64_t w = 0; w < int64_t(windows.size()); ++w) {
            for (int64_t at = 0; at < windows[w].rows;) {
                const int64_t start = used+(pieces ? across : 0), fits = (limit-start)/work(windows[w]);
                if (start >= limit || fits < 1) {
                    if (!pieces || ++core == cores) return false;
                    used = pieces = 0;
                    continue;
                }
                const int64_t n = std::min(fits, windows[w].rows-at);
                if (out) (*out)[core].push_back({h, w, at, n});
                used = start+n*work(windows[w]), at += n, ++pieces;
            }
        }
    }
    return true;
}
} // namespace

// Rows [first, last) of a card. entries: [count, 4]: the row behind some rows, the first tile of keys that they see, the one behind the last, and who
// sends them. Rows that see several ranges are there for each. most: rows that a core has at a time, block: keys that come at once. hidden: rows of
// key tile 0 that are none. times: how often the keys come. out: [cores, words]. Returns how many words a core needs at most: more than `words`, and
// nothing is there.
extern "C" int rapid_attention(const int64_t* entries, int64_t count, int64_t first, int64_t last, int64_t heads, int64_t cores, int64_t most,
                               int64_t block, int64_t hidden, int64_t times, int64_t words, uint32_t* out) {
    if (!entries || !out || heads < 1 || cores < 1 || most < 1 || block < 1 || times < 1 || first < 0 || last < first) return -1;
    std::vector<Window> windows;
    int64_t total = 0, largest = 0;
    for (int64_t i = 0, before = 0; i < count;) {
        const int64_t end = entries[4*i], from = std::max(before, first), to = std::min(end, last);
        Window w{from, to-from, 0, none, entries+4*i, 0};
        for (; i < count && entries[4*i] == end; ++i, ++w.count) {
            if (entries[4*i+2] <= entries[4*i+1]) return -1;
            w.keys += entries[4*i+2]-entries[4*i+1];
        }
        w.zero = zero_of(w, block);
        before = end;
        if (w.rows < 1) continue;
        windows.push_back(w);
        total += heads*w.rows*work(w), largest = std::max(largest, work(w));
    }
    int64_t low = std::max(largest, (total+cores-1)/cores), high = low;
    while (!share(windows, heads, cores, high, nullptr)) high += low;
    while (low < high) {                                // the least share with which all rows have a core
        const int64_t middle = (low+high)/2;
        if (share(windows, heads, cores, middle, nullptr)) high = middle;
        else low = middle+1;
    }
    std::vector<std::vector<Piece>> pieces(cores);
    share(windows, heads, cores, high, &pieces);

    std::vector<int64_t> rows(cores);
    int64_t passes = 1;
    for (int64_t c = 0; c < cores; ++c) {
        for (const Piece& p : pieces[c]) rows[c] += p.rows;
        passes = std::max(passes, (rows[c]+most-1)/most);
    }
    const auto blocks = [&](const Piece& p) { return (windows[p.window].keys+block-1)/block; };
    std::vector<std::vector<uint32_t>> pages(cores, {uint32_t(passes), uint32_t(hidden)});
    std::vector<int64_t> before(cores);                 // blocks that a core has had in the passes so far
    for (int64_t pass = 0; pass < passes; ++pass) {
        std::vector<std::vector<Piece>> now(cores);
        for (int64_t c = 0; c < cores; ++c) {
            int64_t from = rows[c]*pass/passes, to = rows[c]*(pass+1)/passes, at = 0;
            for (const Piece& p : pieces[c]) {
                const int64_t a = std::max(from, at), b = std::min(to, at+p.rows);
                if (a < b) now[c].push_back({p.head, p.window, p.first+a-at, b-a});
                at += p.rows;
            }
        }
        const auto same = [](const Piece& a, const Piece& b) { return a.head == b.head && a.window == b.window; };
        // The first core with the first piece of core c, the core from which c takes it, and how many take one from c: always its last piece.
        std::vector<int64_t> leads(cores), givers(cores), takers(cores);
        for (int64_t c = 0; c < cores; ++c) {
            leads[c] = givers[c] = c;
            if (c && !now[c].empty() && !now[c-1].empty() && same(now[c].front(), now[c-1].back())) {
                leads[c] = now[c-1].size() == 1 ? leads[c-1] : c-1;
                givers[c] = leads[c]+(c-leads[c]-1)/2;
                ++takers[givers[c]];
            }
        }
        for (int64_t c = 0; c < cores; ++c) {           // the piece that others wait for comes first
            if (takers[c] && now[c].size() > 1) std::rotate(now[c].begin(), now[c].end()-1, now[c].end());
        }
        std::vector<int64_t> once(cores);               // blocks of a core in this pass, each time
        for (int64_t c = 0; c < cores; ++c)
            for (const Piece& p : now[c]) once[c] += blocks(p);
        for (int64_t c = 0; c < cores; ++c) {
            auto& page = pages[c];
            page.push_back(uint32_t(now[c].size()));
            const int64_t from = givers[c];
            for (size_t i = 0; i < now[c].size(); ++i) {
                const Piece& p = now[c][i];
                const Window& w = windows[p.window];
                const bool takes = from != c && same(p, now[from].front()), gives = takers[c] && i == 0;
                if (gives && blocks(p) > 2)
                    for (const Piece& other : now[c]) if (blocks(other) != blocks(p)) return -1;    // its blocks would not be equally far apart
                for (int64_t value : {p.head, w.first+p.first, p.rows, w.keys, w.zero, takes ? 1+from : 0, takes ? before[from] : 0,
                                      takes ? int64_t(now[from].size()) : 0, takes ? once[from] : 0, gives ? takers[c] : 0, w.count})
                    page.push_back(uint32_t(value));
                for (int64_t r = 0; r < w.count; ++r)
                    for (int64_t k = 1; k < 4; ++k) page.push_back(uint32_t(w.ranges[4*r+k]));
            }
        }
        for (int64_t c = 0; c < cores; ++c) before[c] += times*once[c];
    }
    int64_t need = 0;
    for (const auto& page : pages) need = std::max(need, int64_t(page.size()));
    if (need <= words)
        for (int64_t c = 0; c < cores; ++c) {
            std::copy(pages[c].begin(), pages[c].end(), out+c*words);
            std::fill(out+c*words+pages[c].size(), out+(c+1)*words, 0);
        }
    return int(need);
}
