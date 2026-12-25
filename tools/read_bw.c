// Sequential reads for sizing the host expert store. This is not a GEMV benchmark.
// gcc -O3 -march=znver4 -fopenmp tools/read_bw.c -o read_bw
// OMP_PLACES=cores OMP_PROC_BIND=close ./read_bw
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static int compare(const void *x, const void *y) {
    double a = *(const double *)x, b = *(const double *)y;
    return (a > b) - (a < b);
}

int main(void) {
    const size_t bytes = 1UL << 30;
    const size_t count = bytes / sizeof(uint64_t);
    uint64_t *data = aligned_alloc(4096, bytes);
    if (!data) return 1;
    for (size_t i = 0; i < count; ++i) data[i] = i;
    const int threads[] = {1, 4, 6};
    omp_set_dynamic(0);
    for (size_t j = 0; j < sizeof(threads)/sizeof(threads[0]); ++j) {
        double rates[9];
        int workers = threads[j];
        for (int pass = -1; pass < 9; ++pass) {
            uint64_t total = 0;
            double start = omp_get_wtime();
            #pragma omp parallel for simd num_threads(workers) schedule(static) reduction(+:total)
            for (size_t i = 0; i < count; ++i) total += data[i];
            double dt = omp_get_wtime() - start;
            if (total != count * (count - 1) / 2) return 2;
            if (pass >= 0) rates[pass] = bytes / dt / 1e9;
        }
        qsort(rates, 9, sizeof(double), compare);
        printf("%d threads, 1 GiB reads, GB/s min %.2f median %.2f max %.2f\n",
               workers, rates[0], rates[4], rates[8]);
    }
    free(data);
}
