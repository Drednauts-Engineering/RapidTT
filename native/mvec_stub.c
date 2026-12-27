// aarch64 glibc libmvec lacks the 8-wide float variants gcc emits for
// _ZGVdN8v_*; provide them as per-lane scalar loops (still vectorizable
// by the caller's ABI: these take/return 8-float vectors in registers).
#include <math.h>
typedef float v8f __attribute__((vector_size(32)));
typedef double v4d __attribute__((vector_size(32)));
v8f _ZGVdN8v_expf(v8f x) { v8f r; for (int i=0;i<8;++i) r[i]=expf(x[i]); return r; }
v4d _ZGVdN4v_exp(v4d x) { v4d r; for (int i=0;i<4;++i) r[i]=exp(x[i]); return r; }
