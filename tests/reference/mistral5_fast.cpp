// What mistral5_fast.py does not leave to PyTorch, and the counting of mistral5_routes.py. Every call takes one thread: Python makes them from
// several.
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <immintrin.h>
#include <vector>

// One head of the linear attention for the rows of a sequence. A row has `heads` of them, and the pointers are at this one's.
// q [K], k [updates, K], v [updates, V], stay, beta [updates] -> out [V]. S [V, K]: the state before the first row, then after the last.
extern "C" void delta(const float* q, const float* k, const float* v, const float* stay, const float* beta, float* out, float* S,
                      int64_t rows, int64_t heads, int64_t updates, int64_t V, int64_t K) {
    const float scale = 1/std::sqrt(float(K));
    for (int64_t t = 0; t < rows; ++t) {
        for (int64_t i = 0; i < V; ++i) {               // a value has nothing to do with the others
            float* s = S+i*K;
            for (int64_t j = 0; j < K; ++j) s[j] *= *stay;
            for (int64_t u = 0; u < updates; ++u) {
                const float* key = k+u*K;
                float dot = 0;
                for (int64_t j = 0; j < K; ++j) dot += s[j]*key[j];
                const float step = beta[u]*(v[u*V+i]-dot);
                for (int64_t j = 0; j < K; ++j) s[j] += step*key[j];
            }
            float dot = 0;
            for (int64_t j = 0; j < K; ++j) dot += s[j]*q[j];
            out[i] = dot*scale;
        }
        q += heads*K, k += heads*updates*K, v += heads*updates*V, stay += heads, beta += heads*updates, out += heads*V;
    }
}

static float power(uint32_t exponent) {                 // as FP32 has it: 2^(exponent-127)
    float x;
    exponent <<= 23;
    std::memcpy(&x, &exponent, 4);
    return x;
}

// mxfp4() of mistral5.py: codes [outputs, inputs/2] and scales [outputs, inputs/32] -> out [outputs, inputs]. groups: outputs*inputs/32.
extern "C" void mxfp4(const uint8_t* codes, const uint8_t* scales, float* out, int64_t groups) {
    const auto twice = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12), low = _mm_set1_epi8(15);
    for (; groups; --groups, ++scales, codes += 16, out += 32) {
        const auto unit = _mm256_set1_ps(power(*scales)/2);
        const auto pairs = _mm_loadu_si128(reinterpret_cast<const __m128i*>(codes));
        const auto even = _mm_and_si128(pairs, low), odd = _mm_and_si128(_mm_srli_epi16(pairs, 4), low);
        const __m128i half[2] = {_mm_shuffle_epi8(twice, _mm_unpacklo_epi8(even, odd)), _mm_shuffle_epi8(twice, _mm_unpackhi_epi8(even, odd))};
        for (int i = 0; i < 4; ++i)
            _mm256_storeu_ps(out+8*i, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(i%2 ? _mm_srli_si128(half[i/2], 8) : half[i/2])), unit));
    }
}

// unpack() of rapidtt/nn/weights.py for bits = 2, 4 or 8, and out as [columns, rows]: the matrix of the release again, [outputs, inputs].
extern "C" void unpack(const uint8_t* tiles, int bits, int64_t down, int64_t across, float* out) {
    for (int64_t i = 0; i < down*across; ++i, tiles += 64+128*bits) {
        float tile[32][32];
        for (int line = 0; line < 64; ++line) {         // 16 values of a row that share an exponent
            const uint8_t* code = tiles+64+line*2*bits;
            const float unit = power(tiles[line])/(1 << (bits-2));
            for (int j = 0; j < 16; ++j) {
                const int c = code[j*bits/8] >> j*bits%8 & ((1 << bits)-1), top = 1 << (bits-1);
                tile[line/16%2*16+j][line/32*16+line%16] = (c & top ? top-c : c)*unit;
            }
        }
        for (int64_t c = 0; c < 32; ++c) std::memcpy(out+((i%across*32+c)*down+i/across)*32, tile[c], sizeof tile[c]);
    }
}

// Experts on a card: those of `home` always, and beside them `room` others that were fetched. ids [count] is the order in which they are used.
// Which one goes when the room is full: rule 0, the first that came; 1, too, but one that was used since then stays for another round; 2, the one
// that was not used for the longest time. ring [size]: what is there at the beginning, the first to go first. fetched [count]: 1 where an
// expert was missing.
extern "C" void fetches(const int32_t* ids, int64_t count, const uint8_t* home, int64_t experts, const int32_t* ring, int64_t size, int64_t room, int rule,
                        uint8_t* fetched) {
    struct Use { int32_t expert; int64_t time; };
    std::deque<Use> line;                               // the next one to go is in front
    std::vector<int64_t> last(experts, -1);             // time of its place in the line, -1: not there
    std::vector<char> used(experts);
    int64_t there = 0;
    for (int64_t t = -size; t < count; ++t) {
        const int32_t e = t < 0 ? ring[size+t] : ids[t];
        if (home[e]) continue;
        const bool missing = last[e] < 0;
        if (t >= 0) fetched[t] = missing;
        if (!missing) used[e] = 1;
        if (!room || (!missing && rule != 2)) continue;
        if (missing) {
            while (there == room) {
                const auto next = line.front();
                line.pop_front();
                if (rule == 1 && used[next.expert]) used[next.expert] = 0, line.push_back(next);
                else if (last[next.expert] == next.time) last[next.expert] = -1, --there;       // else it was used again later
            }
            ++there, used[e] = 0;
        }
        last[e] = t+size;
        line.push_back({e, t+size});
    }
}
