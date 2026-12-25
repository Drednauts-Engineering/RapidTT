#include <cstdint>
#include <cstring>
#include <limits>

// The drafts of DFlash-2 (rapidtt/nn/flash.py). Every row has some words, the best ones by the head, with their logits. From the first word of
// a block on the next one is always that with the largest  logit + sum over k of before[last word, k] * gate[k] * after[word, k].
//
// before, after: [vocab, rank]. words, logits: [rows, candidates], gates: [rows, width], width >= rank, the bits of BF16. A block has `depth` rows
// behind the row of its first word, one block after the other. first [blocks]: the first words, out [blocks, depth]: the drafts.
extern "C" int rapid_nn_drafts(const float* before, const float* after, int64_t vocab, int rank, const uint32_t* words, const float* logits, int candidates,
                               const uint16_t* gates, int width, const int64_t* first, int blocks, int depth, int64_t* out) {
    if (!before || !after || !words || !logits || !gates || !first || !out || rank < 1 || rank > 1024 || width < rank || candidates < 1 || blocks < 0 || depth < 1)
        return -1;
    const int64_t rows = int64_t(blocks)*(depth+1);
    for (int64_t i = 0; i < rows*candidates; ++i) {
        if (words[i] >= uint64_t(vocab)) return -2;
        __builtin_prefetch(after+int64_t(words[i])*rank);
    }
    for (int b = 0; b < blocks; ++b) {
        int64_t last = first[b];
        if (last < 0 || last >= vocab) return -2;
        for (int d = 0; d < depth; ++d) {
            const int64_t row = int64_t(b)*(depth+1)+1+d;
            float gate[1024];
            for (int k = 0; k < rank; ++k) {
                const uint32_t bits = uint32_t(gates[row*width+k]) << 16;
                std::memcpy(gate+k, &bits, 4);
            }
            const float* from = before+last*rank;
            for (int k = 0; k < rank; ++k) gate[k] *= from[k];
            float most = -std::numeric_limits<float>::infinity();
            last = words[row*candidates];
            for (int c = 0; c < candidates; ++c) {
                const uint32_t word = words[row*candidates+c];
                const float* to = after+int64_t(word)*rank;
                float sum = 0;
                #pragma omp simd reduction(+:sum)
                for (int k = 0; k < rank; ++k) sum += gate[k]*to[k];
                if (const float all = logits[row*candidates+c]+sum; all > most) most = all, last = word;
            }
            out[int64_t(b)*depth+d] = last;
        }
    }
    return 0;
}
