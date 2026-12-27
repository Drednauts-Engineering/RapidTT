// Draws one token from a row of logits. rapidtt/host_sampler.py says in what order the options apply, and
// tests/sampler_reference.py does the same in NumPy. All scratch is per calling thread. Only the sparse edits cross the
// ABI. CMakeLists.txt gives this file flags of its own. V is the length of a row: the vocabulary, a multiple of 64.
#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <numeric>
#include <thread>
#include <vector>
#if defined(__x86_64__)
#include <immintrin.h>
#else
#include "avx2neon_min.h"   // AVX2/SSE shim for other hosts (aarch64 NEON)
#endif
extern "C" __m256 _ZGVdN8v_expf(__m256);        // libmvec
extern "C" __m256d _ZGVdN4v_exp(__m256d);
namespace {
constexpr int most = 1 << 18, bins = 8192, small = 512, block = 64, lanes = 6;
static_assert(most % block == 0);
struct Edit { int id, count; float bias; }; // -2 mask, -1 bias only, 0 prompt, >0 output count
struct Options {
    double temp, top_p, min_p, repetition, presence, frequency;
    int top_k, n_top, vocab;
};
struct Result { double pd, lp, scores[20]; int ids[20]; };
struct Scratch {
    float x[most], w[most];
    double mass[bins], blocks[most/block];
    int ids[most];
};
alignas(64) thread_local Scratch work;
struct Order {
    const float* x;
    bool operator()(int a, int b) const {
        return x[a] > x[b] || (x[a] == x[b] && a < b);
    }
};

// Stream raw words exactly once, applying edits only to affected vectors.
// Each SIMD lane keeps its first maximum, then reduce by value and ID.
template<bool sparse>
int peak(const float* raw, const Edit* edit, int left, const Options& opt, float& raw_max) {
    const int V = opt.vocab;
    const float* x = sparse ? work.x : raw;
    int best = 0;
    auto apply = [&]() {
        const auto [id, count, bias] = *edit++;
        --left;
        if (count == -2) return -INFINITY;
        double v = double(raw[id]) + bias;
        if (count >= 0) v = v > 0 ? v / opt.repetition : v * opt.repetition;
        if (count > 0) v -= opt.frequency * count + opt.presence;
        return float(v);
    };
    __m256 high = _mm256_set1_ps(-INFINITY), original = high;
    __m256i arg = _mm256_setzero_si256(), invalid = arg;
    const auto sign = _mm256_set1_epi32(0x7fffffff);
    for (int i=0; i<V; i+=8) {
        __m256 v = _mm256_loadu_ps(raw+i);
        invalid = _mm256_max_epi32(invalid, _mm256_and_si256(_mm256_castps_si256(v), sign));
        if constexpr (sparse) {
            original = _mm256_max_ps(original, v);
            _mm256_store_ps(work.x+i,v);
            if (left && edit->id < i+8) {
                do {
                    const int id = edit->id;
                    work.x[id] = apply();
                } while (left && edit->id < i+8);
                v = _mm256_load_ps(work.x+i);
            }
        }
        const auto gt = _mm256_cmp_ps(v,high,_CMP_GT_OQ);
        arg = _mm256_blendv_epi8(arg, _mm256_set1_epi32(i), _mm256_castps_si256(gt));
        high = _mm256_max_ps(high,v);
    }
    if (_mm256_movemask_epi8(_mm256_cmpgt_epi32(invalid,_mm256_set1_epi32(0x7f7fffff)))) return -1;
    int idx[8]; float raw_high[8];
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(idx),arg);
    _mm256_storeu_ps(raw_high,sparse ? original : high);
    raw_max = *std::max_element(raw_high,raw_high+8);
    for (int j=0;j<8;j++) if (Order{x}(idx[j]+j,best)) best=idx[j]+j;
    return std::isfinite(x[best]) ? best : -2;
}

// A bounded heap with a SIMD cutoff. A later ID cannot win a cutoff tie.
void leaders(int V,const float* x,int k,int* ids) {
    const Order before{x};
    std::iota(ids,ids+k,0);
    std::make_heap(ids,ids+k,before);
    auto insert = [&](int i) {
        if (x[i] <= x[ids[0]]) return;
        std::pop_heap(ids,ids+k,before);
        ids[k-1]=i;
        std::push_heap(ids,ids+k,before);
    };
    int i=k;
    for (;i+8<=V;i+=8) {
        unsigned mask = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(x+i),
                                               _mm256_set1_ps(x[ids[0]]),_CMP_GT_OQ));
        for (;mask;mask&=mask-1) insert(i+__builtin_ctz(mask));
    }
    for (;i<V;i++) insert(i);
    std::sort_heap(ids,ids+k,before);
}

// With top_p=1 the draw follows the order in which NumPy 1.26 partitions, before
// any sort: the sampler was in NumPy once, and a seed keeps its tokens. This is
// its median-of-three indirect selection, with a bounded fallback. NumPy 2 has
// another order. tests/sampler_reference.py has this one too.
void partition_ids(int V,const float* x,int k,int* ids) {
    std::iota(ids,ids+V,0);
    auto higher = [&](int i,int j) { return x[ids[i]]>x[ids[j]]; };
    int lo=0, hi=V-1;
    if (k<3) {
        for (int i=0;i<=k;++i) {
            int n=i;
            for (int j=i+1;j<V;++j) if (higher(j,n)) n=j;
            std::swap(ids[n],ids[i]);
        }
        return;
    }
    for (int tries=0;lo+1<hi;++tries) {
        if (tries==32) {
            std::nth_element(ids+lo,ids+k,ids+hi+1,Order{x});
            return;
        }
        const int mid=(lo+hi)/2;
        if (higher(hi,mid)) std::swap(ids[hi],ids[mid]);
        if (higher(hi,lo)) std::swap(ids[hi],ids[lo]);
        if (higher(lo,mid)) std::swap(ids[lo],ids[mid]);
        std::swap(ids[mid],ids[lo+1]);
        int a=lo+1,b=hi;
        // On large partitions, compare 64 indices per side before pairing
        // misplaced elements. Process swaps in the scalar scan order.
        const auto pivot = _mm256_set1_ps(x[ids[lo]]);
        int l=a+1, r=b-64;
        auto bits = [&](int off, bool left) {
            uint64_t mask=0;
#pragma GCC unroll 8
            for (int j=0;j<64;j+=8) {
                auto pos=ids+off+(left ? j : 56-j);
                auto index=_mm256_loadu_si256(reinterpret_cast<__m256i*>(pos));
                if (!left) index=_mm256_permutevar8x32_epi32(index,_mm256_setr_epi32(7,6,5,4,3,2,1,0));
                auto v=_mm256_i32gather_ps(x,index,4);
                auto cmp=left ? _mm256_cmp_ps(v,pivot,_CMP_LE_OQ) : _mm256_cmp_ps(v,pivot,_CMP_GE_OQ);
                mask |= uint64_t(_mm256_movemask_ps(cmp))<<j;
            }
            return mask;
        };
        uint64_t low=0,high=0;
        while (l+64<=r) {
            if (!low) {
                low=bits(l,true);
                if (!low) { a=l+63; l+=64; continue; }
            }
            if (!high) {
                high=bits(r,false);
                if (!high) { b=r; r-=64; continue; }
            }
            if ((low & high)==UINT64_MAX) {
                // Flat rows: swap two entire reversed blocks in one pass.
                const auto rev=_mm256_setr_epi32(7,6,5,4,3,2,1,0);
                for (int j=0;j<64;j+=8) {
                    auto u=reinterpret_cast<__m256i*>(ids+l+j);
                    auto v=reinterpret_cast<__m256i*>(ids+r+56-j);
                    auto temp=_mm256_permutevar8x32_epi32(_mm256_loadu_si256(u),rev);
                    _mm256_storeu_si256(u,_mm256_permutevar8x32_epi32(_mm256_loadu_si256(v),rev));
                    _mm256_storeu_si256(v,temp);
                }
                low=high=0;
            }
            while (low && high) {
                a=l+__builtin_ctzll(low);
                b=r+63-__builtin_ctzll(high);
                std::swap(ids[a],ids[b]);
                low &= low-1;
                high &= high-1;
            }
            if (!low) { a=l+63; l+=64; }
            if (!high) { b=r; r-=64; }
        }
        do {
            while (higher(++a,lo)) {}
            while (higher(lo,--b)) {}
            if (a>b) break;
            std::swap(ids[a],ids[b]);
        } while (true);
        std::swap(ids[b],ids[lo]);
        if (b>=k) hi=b-1;
        if (b<=k) lo=a;
    }
    if (lo+1==hi && higher(hi,lo)) std::swap(ids[lo],ids[hi]);
}

// Preserve the membership of a tie that straddles the top-k boundary of
// partition_ids(). For ordinary inputs a heap avoids partitioning the vocabulary.
void ordered_top(int V,const float* x,int k) {
    if (k>512) {
        partition_ids(V,x,k-1,work.ids);
        std::sort(work.ids,work.ids+k,Order{x});
        return;
    }
    leaders(V,x,k+1,work.ids);
    if (x[work.ids[k-1]] == x[work.ids[k]]) {
        partition_ids(V,x,k-1,work.ids);
        std::sort(work.ids,work.ids+k,Order{x});
    }
}

double raw_normalizer(int V,const float* x,float mx) {
    double sum=0;
    __m256d acc = _mm256_setzero_pd();
    for (int i=0;i<V;i+=4) {
        auto d = _mm256_sub_pd(_mm256_cvtps_pd(_mm_loadu_ps(x+i)),_mm256_set1_pd(mx));
        // exp(-746) rounds to zero even in double.
        auto valid = _mm256_cmp_pd(d,_mm256_set1_pd(-746),_CMP_GT_OQ);
        acc = _mm256_add_pd(acc,_mm256_and_pd(valid,_ZGVdN4v_exp(_mm256_and_pd(d,valid))));
    }
    double lane[4];
    _mm256_storeu_pd(lane,acc);
    for (double v:lane) sum+=v;
    return mx+std::log(sum);
}

void raw_logprobs(int V,const float* x,float mx,int tok,int k,bool flat,Result& out) {
    const double lse = flat ? mx+std::log(double(V)) : raw_normalizer(V,x,mx);
    out.lp = x[tok]-lse;
    if (k) {
        ordered_top(V,x,k);
        std::copy_n(work.ids,k,out.ids);
        for (int i=0;i<k;++i) out.scores[i]=x[out.ids[i]]-lse;
    }
}

// Positive float bits are monotonic. Coarse bins group contiguous ranks.
// Resolve only the bins containing the cutoff and the draw, with exact
// descending logit / ascending token order inside each bin.
constexpr int base = (0x3f800000 >> 15) - (bins-1);
inline int bucket(float v) {
    uint32_t bits;
    std::memcpy(&bits,&v,4);
    return std::clamp(int(bits>>15)-base,0,bins-1);
}
int members(int V,const float* x,int b) {
    int n=0;
    const auto target = _mm256_set1_epi32(base+b);
    for (int i=0;i<V;i+=8) {
        auto w = _mm256_load_ps(work.w+i);
        auto key = _mm256_srli_epi32(_mm256_castps_si256(w),15);
        auto eq = _mm256_cmpeq_epi32(key,target);
        if (!b) eq = _mm256_andnot_si256(_mm256_cmpgt_epi32(key,target),
                                           _mm256_castps_si256(_mm256_cmp_ps(w,_mm256_setzero_ps(),_CMP_GT_OQ)));
        unsigned mask = _mm256_movemask_ps(_mm256_castsi256_ps(eq));
        for (;mask;mask&=mask-1) work.ids[n++]=i+__builtin_ctz(mask);
    }
    if (!std::is_sorted(work.ids,work.ids+n,Order{x}))
        std::sort(work.ids,work.ids+n,Order{x});
    return n;
}

using Random = double (*)();
struct Draw {
    int draft, exclude;
    double u;
    Random next;
    Result& out;

    // Delay the second RNG call until an actual rejection. Return the
    // position in the original CDF, skipping the excluded interval.
    double position(double mass,double pre,double weight) {
        out.pd = weight / mass;
        if (draft>=0) {
            if (u < out.pd) return -1;
            u = next();
        }
        double t = u * (mass-weight);
        return t >= pre ? t+weight : t;
    }
    int list(int n, double mass, double p) {
        double sum=0, pre=0, weight=0;
        int end=0;
        for (;end<n;++end) {
            int id = work.ids[end];
            if (id==exclude) { pre=sum; weight=work.w[id]; }
            sum+=work.w[id];
            if (p<1 && sum >= mass*(p-1.e-12)) { ++end; break; }
        }
        if (sum<=0 || (draft<0 && sum<=weight)) return -3;
        double target=position(sum,pre,weight);
        if (target<0) return draft;
        double acc=0;
        int last=-3;
        for (int j=0;j<end;++j) {
            int id=work.ids[j];
            if (id!=exclude && work.w[id]>0) last=id;
            acc+=work.w[id];
            if (acc>target && id!=exclude) return id;
        }
        return last;
    }
};

// A tied row has unit weights throughout. Avoid exponentiation and sorting.
// Check the endpoints first so ordinary rows need no second scan.
bool uniform(int V,const float* x,float mx) {
    if (x[0]!=mx || x[V-1]!=mx) return false;
    for (int i=0;i<V;i+=8)
        if (_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(x+i),_mm256_set1_ps(mx),_CMP_NEQ_OQ)))
            return false;
    return true;
}

int uniform_draw(int V, const float* x, double p, Draw& draw) {
    int kept=V;
    if (p<1) {
        // At exact boundaries, reproduce NumPy's left-to-right CDF.
        double cum=0;
        kept=0;
        do { cum+=1./V; ++kept; } while (cum<p-1.e-12 && kept<V);
        if (kept<=4096) {
            partition_ids(V,x,4095,work.ids);
            std::sort(work.ids,work.ids+4096,Order{x});
            for (int j=0;j<kept;++j) work.w[work.ids[j]]=1;
            return draw.list(kept,kept,1.);
        }
    }
    const int skip=draw.exclude;
    double weight=skip>=0 && skip<kept ? 1. : 0.;
    double target=draw.position(kept,skip,weight);
    return target<0 ? draw.draft : std::min(kept-1,int(target));
}

template<bool nucleus>
int sample(const float* x,float mx,const Options& opt,Draw& draw) {
    const int V = opt.vocab;
    const float inv = float(std::min(1./opt.temp, double(__FLT_MAX__)));
    const float lo = float(opt.min_p);
    const int skip = draw.exclude;
    int n=0;
    double total=0;
    // Collect sharp candidates while summing the *entire* distribution.
    // Each 64-token block has its own sum for untruncated ID-order draws.
    for (int start=0;start<V;start+=block) {
        double sum=0;
        __m256d left=_mm256_setzero_pd(),right=left;
        for (int i=start;i<start+block;i+=8) {
            auto d = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(x+i),_mm256_set1_ps(mx)),
                                   _mm256_set1_ps(inv));
            auto valid = _mm256_cmp_ps(d,_mm256_set1_ps(-104),_CMP_GT_OQ);
            auto w = _mm256_and_ps(valid,_ZGVdN8v_expf(_mm256_and_ps(d,valid)));
            if (lo>0) w = _mm256_and_ps(w,_mm256_cmp_ps(w,_mm256_set1_ps(lo),_CMP_GE_OQ));
            _mm256_store_ps(work.w+i,w);
            left=_mm256_add_pd(left,_mm256_cvtps_pd(_mm256_castps256_ps128(w)));
            right=_mm256_add_pd(right,_mm256_cvtps_pd(_mm256_extractf128_ps(w,1)));
            if (nucleus && n<small) {
                unsigned mask=_mm256_movemask_ps(_mm256_cmp_ps(w,_mm256_set1_ps(1.e-4f),_CMP_GE_OQ));
                for (;mask;mask&=mask-1) work.ids[n++]=i+__builtin_ctz(mask);
            }
        }
        double lane[4];
        _mm256_storeu_pd(lane,_mm256_add_pd(left,right));
        sum=(lane[0]+lane[1])+(lane[2]+lane[3]);
        if (!nucleus) work.blocks[start/block]=sum;
        total+=sum;
    }
    if (!nucleus) {
        double weight=skip>=0 ? work.w[skip] : 0;
        if (total<=weight && draw.draft<0) return -3;
        draw.out.pd=weight/total;
        if (draw.draft>=0) {
            if (draw.u<draw.out.pd) return draw.draft;
            draw.u=draw.next();
        }
        double target=draw.u*(total-weight), acc=0;
        int last=-3;
        for (int j=0;j<V/block;++j) {
            double s=work.blocks[j]-(skip>=0 && skip/block==j ? weight : 0);
            if (s<=0) continue;
            if (acc+s>target) {
                for (int i=j*block;i<(j+1)*block;++i) if (i!=skip && work.w[i]>0) {
                    last=i;
                    acc+=work.w[i];
                    if (acc>target) return i;
                }
                return last;
            }
            acc+=s;
        }
        return last;
    }
    if (n<small) {
        double mass=0;
        for (int i=0;i<n;++i) mass+=work.w[work.ids[i]];
        if (mass >= total*opt.top_p) {
            std::sort(work.ids,work.ids+n,Order{x});
            return draw.list(n,total,opt.top_p);
        }
    }
    std::fill_n(work.mass,bins,0.);
    for (int i=0;i<V;++i) if (const float w=work.w[i]; w>0) work.mass[bucket(w)]+=w;
    const double cutoff=total*(opt.top_p-1.e-12);
    int b=bins-1;
    double prefix=0;
    while (b>0 && prefix+work.mass[b]<cutoff) prefix+=work.mass[b--];
    n=members(V,x,b);
    int kept=0, last=-1;
    while (kept<n) {
        last=work.ids[kept++];
        prefix+=work.w[last];
        if (prefix>=cutoff) break;
    }
    const bool included=skip>=0 && last>=0 && (skip==last || Order{x}(skip,last));
    const double weight=included ? work.w[skip] : 0;
    if (prefix<=weight && draw.draft<0) return -3;
    draw.out.pd=weight/prefix;
    if (draw.draft>=0) {
        if (draw.u<draw.out.pd) return draw.draft;
        draw.u=draw.next();
    }
    double target=draw.u*(prefix-weight), acc=0;
    for (int j=bins-1;j>=b;--j) {
        double s=work.mass[j]-(weight && bucket(work.w[skip])==j ? weight : 0);
        if (j==b || acc+s>target) {
            const int count=j==b ? kept : members(V,x,j);
            int token=-3;
            for (int t=0;t<count;++t) {
                int id=work.ids[t];
                if (id==skip) continue;
                token=id;
                acc+=work.w[id];
                if (acc>target) break;
            }
            return token;
        }
        acc+=s;
    }
    return -3;
}
} // namespace

extern "C" const int rapid_sample_most = most, rapid_sample_lanes = lanes;

extern "C" int rapid_sample_row(const float* raw,const Edit* edits,int n,const Options* opts,
                          int draft,int exclude_id,double u_rand,Random next,Result* out) {
    const Options& opt=*opts;
    const int V = opt.vocab;
    if (V<block || V>most || V%block || draft>=V || exclude_id>=V || opt.n_top>20 || opt.top_k>V) return -4;
    const float* x = n ? work.x : raw;
    float raw_max;
    int id=n ? peak<true>(raw,edits,n,opt,raw_max) : peak<false>(raw,edits,n,opt,raw_max);
    if (id<0) return id;
    const bool greedy = opt.temp==0 || opt.top_k==1;
    const bool truncate_k = opt.top_k>0 && opt.top_k<V;
    const bool flat = !n && ((!greedy && !truncate_k) || opt.n_top>=0) && uniform(V,raw,raw_max);
    if (greedy) {
        out->pd = id==draft;
        if (id==exclude_id) return -3;
    } else {
        Draw draw{draft,draft>=0 ? draft : exclude_id,u_rand,next,*out};
        if (truncate_k) {
            int k=opt.top_k;
            if (opt.top_p==1) partition_ids(V,x,k-1,work.ids);
            else ordered_top(V,x,k);
            double mass=0;
            int keep=0;
            for (int i=0;i<k;++i) {
                int j=work.ids[i];
                float w=float(std::exp((double(x[j])-x[id])/opt.temp));
                if (w>0 && w>=opt.min_p) {
                    work.ids[keep++]=j;
                    work.w[j]=w;
                    mass+=w;
                }
            }
            id=draw.list(keep,mass,opt.top_p);
        } else if (flat) {
            id=uniform_draw(V,x,opt.top_p,draw);
        } else {
            id=opt.top_p<1 ? sample<true>(x,x[id],opt,draw) : sample<false>(x,x[id],opt,draw);
        }
    }
    if (id>=0 && opt.n_top>=0) raw_logprobs(V,raw,raw_max,id,opt.n_top,flat,*out);
    return id;
}

// ---- What the cards tell of a row (rapidtt/nn/draw.py) ---------------------------------------------------------------------------------
// Every core names words, all that are at most e^reach times less likely than the first one of its card, but not more than it has places, and
// says how much smaller they are than the first one. It says the same of the best one that it had no place for, and what all of its words weigh.
namespace {
// each: tiles of a core. words: of a card. limit 0: no soft cap. order: which 32 words of the vocabulary stand in each place, those of all cards behind each other, or null if all are in their order
struct Form { int cards, cores, each, words; double reach, scale, limit; const int* order; };
struct Word { double x, weight; int id; };
constexpr int places = 13, entry = 16;

double bits(uint32_t x) {
    float y;
    std::memcpy(&y, &x, 4);
    return y;
}
double cap(double x, const Form& f) { return f.limit > 0 ? f.limit*std::tanh(f.scale*x/f.limit) : x; }
}

// The word that u draws in the order of the numbers, as rapid_sample_row() does with top_p < 1. told: for every card its cores, 16 words each.
// -5: this does not say which one, it takes the whole row.
extern "C" int rapid_sample_told(const uint32_t* const* told, const Form* form, const Options* opts, double u) {
    const Form& f = *form;
    const bool greedy = opts->temp == 0 || opts->top_k == 1;
    const double heat = greedy ? 1 : float(std::min(1/opts->temp, 1.e6));
    thread_local std::vector<Word> named;
    named.clear();
    double best = -INFINITY, known = -INFINITY, sums[8], first[8];
    if (f.cards < 1 || f.cards > 8) return -4;
    for (int c = 0; c < f.cards; ++c) {
        sums[c] = 0, first[c] = -INFINITY;
        for (int core = 0; core < f.cores; ++core) {
            const uint32_t* w = told[c]+entry*core;
            const int n = w[0] & 0xffff;
            const double largest = bits(w[2]);
            if (n > places) return -4;
            sums[c] += bits(w[1]);
            known = std::max(known, cap(largest-bits(w[0] & 0xffff0000), f));
            for (int i = 0; i < n; ++i) {
                const double x = cap(largest-bits(w[3+i] << 16), f);
                if (!std::isfinite(x)) return -1;
                const int at = c*f.words+core*f.each*32+int(w[3+i] >> 16);
                named.push_back({x, 0, f.order ? 32*f.order[at/32]+at%32 : at});
                first[c] = std::max(first[c], x);
            }
        }
        if (!std::isfinite(sums[c])) return -1;
        best = std::max(best, first[c]);
    }
    if (named.empty()) return -4;
    const auto before = [](const Word& a, const Word& b) { return a.x > b.x || (a.x == b.x && a.id < b.id); };
    if (greedy) return std::min_element(named.begin(), named.end(), before)->id;
    double all = 0;                                     // what all words weigh
    for (int c = 0; c < f.cards; ++c) {
        if (first[c] == -INFINITY) continue;            // a card without words
        all += sums[c]*std::exp((first[c]-best)*heat);
        known = std::max(known, first[c]-(f.reach-.01)/heat);       // the cards compute with a few digits less
    }
    // Only above `known` we have all words. Each of the others weighs `most` or less.
    named.erase(std::partition(named.begin(), named.end(), [&](const Word& w) { return w.x > known; }), named.end());
    std::sort(named.begin(), named.end(), before);
    const double most = std::exp((known-best)*heat);
    double low = 0;                                     // what the words weigh that top_k and min_p leave: from low to high
    int n = 0;
    for (; n < int(named.size()) && (opts->top_k <= 0 || n < opts->top_k); ++n) {
        named[n].weight = std::exp((named[n].x-best)*heat);
        if (named[n].weight < opts->min_p) break;
        low += named[n].weight;
    }
    // Whether these are all of them
    const bool whole = n < int(named.size()) || n == opts->top_k || opts->min_p > most;
    const bool cut_off = opts->top_k > 0 && opts->top_k < opts->vocab;
    const double high = whole ? low : cut_off ? std::min(all, low+(opts->top_k-n)*most) : all;
    if (!cut_off && opts->min_p <= 0) low = high;
    // The first words that together have the part top_p of it, and what they weigh: from least to largest
    const auto nucleus = [&](double mass, bool upper) {
        const double end = mass*(opts->top_p-1.e-12);
        double sum = 0;
        for (int i = 0; i < n; ++i) if ((sum += named[i].weight) >= end) return sum;
        return whole ? sum : upper ? std::min(end+most, high) : end;
    };
    const double least = u*nucleus(low, false), largest = u*nucleus(high, true);
    double sum = 0;
    for (int i = 0; i < n; ++i) {
        sum += named[i].weight;
        if (sum > least) return sum > largest ? named[i].id : -5;
    }
    return whole && n ? named[n-1].id : -5;
}

// A direct draw has no proposal-conditional second RNG call. Independent
// rows can therefore share the exact scalar algorithm with preassigned
// uniforms. One caller per rank in serving. Serialize concurrent callers
// for in-process tests. The caller lends its input pages through the join.
namespace {
struct Lanes {
    std::mutex clients, mu;
    std::condition_variable start, done;
    unsigned generation=0;
    int pending=0, n=0;
    bool stopping=false;
    const float* rows=nullptr;
    const Options* opts=nullptr;
    const double* draws=nullptr;
    int* ids=nullptr;
    std::vector<std::thread> threads;

    void draw(int i) {
        if (i>=n) return;
        Result tmp{};
        ids[i]=rapid_sample_row(rows+opts->vocab*i,nullptr,0,opts,-1,-1,draws[i],nullptr,&tmp);
    }
    void lane(int i) {
        unsigned seen=0;
        std::unique_lock<std::mutex> lock(mu);
        for (;;) {
            start.wait(lock,[&]{return stopping || generation!=seen;});
            if (stopping) return;
            seen=generation;
            lock.unlock();
            draw(i);
            lock.lock();
            if (--pending==0) done.notify_one();
        }
    }
    void close() {
        { std::lock_guard<std::mutex> lock(mu); stopping=true; }
        start.notify_all();
        for (auto& t:threads) if (t.joinable()) t.join();
    }
    Lanes() {
        try {
            for (int i=1;i<lanes;++i) threads.emplace_back(&Lanes::lane,this,i);
        } catch (...) { close(); }
    }
    ~Lanes() { close(); }
    int apply(const float* input,int count,const Options* o,const double* u,int* output) {
        std::lock_guard<std::mutex> single(clients);
        std::unique_lock<std::mutex> lock(mu);
        if (stopping) return 0;
        rows=input; n=count; opts=o; draws=u; ids=output; pending=lanes-1; ++generation;
        lock.unlock();
        start.notify_all();
        draw(0);
        lock.lock();
        done.wait(lock,[&]{return pending==0;});
        return 1;
    }
};
}
// n: up to `lanes`.
extern "C" int rapid_sample_rows(const float* input,int n,const Options* o,const double* u,int* output) {
    static Lanes pool;
    return pool.apply(input,n,o,u,output);
}
