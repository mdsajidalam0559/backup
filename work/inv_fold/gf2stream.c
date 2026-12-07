// gf2stream.c -- streaming GF(2) span builder with membership checkpoints.
// stdin: int32 nwords, int32 ntargets, ntargets vectors (nwords uint64 each), then records:
//   'G' + vector           : generator
//   'C' + int32 tag        : checkpoint -> prints "CP tag rank r targets b0 b1 ..." (1 = in span)
//   'E'                    : end
// Echelon form keyed by the highest set bit; batch-parallel reduction with OpenMP.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int NW;
static uint64_t *rows;      // maxrank * NW
static int rank_ = 0, maxrank;
static int *pivrow;         // NW*64 -> row or -1

static int topbit(const uint64_t *v, int from_w) {
    for (int w = from_w; w >= 0; w--)
        if (v[w]) return w * 64 + 63 - __builtin_clzll(v[w]);
    return -1;
}

// reduce v while its top bit is a pivot; returns top bit (or -1 if zero)
static int reduce(uint64_t *v, int nrows_limit) {
    int h = topbit(v, NW - 1);
    while (h >= 0) {
        int r = pivrow[h];
        if (r < 0 || r >= nrows_limit) return h;
        const uint64_t *row = rows + (size_t)r * NW;
        int hw = h >> 6;
        for (int w = 0; w <= hw; w++) v[w] ^= row[w];
        h = topbit(v, hw);
    }
    return -1;
}

static int readall(void *buf, size_t n) {
    return fread(buf, 1, n, stdin) == n;
}

int main(int argc, char **argv) {
    int32_t nw, nt;
    if (!readall(&nw, 4) || !readall(&nt, 4)) return 1;
    NW = nw;
    maxrank = argc > 1 ? atoi(argv[1]) : 200000;
    if (maxrank > NW * 64) maxrank = NW * 64;
    rows = (uint64_t *)malloc((size_t)maxrank * NW * 8);
    pivrow = (int *)malloc(sizeof(int) * NW * 64);
    for (int i = 0; i < NW * 64; i++) pivrow[i] = -1;
    uint64_t *tg = (uint64_t *)malloc((size_t)nt * NW * 8);
    for (int t = 0; t < nt; t++) readall(tg + (size_t)t * NW, NW * 8);
    const int B = 2048;
    uint64_t *batch = (uint64_t *)malloc((size_t)B * NW * 8);
    uint64_t *tmp = (uint64_t *)malloc((size_t)NW * 8);
    int nb = 0;
    long ngen = 0;
    for (;;) {
        char tag;
        int end = !readall(&tag, 1) || tag == 'E';
        int cp = 0;
        int32_t cptag = 0;
        if (!end && tag == 'G') {
            readall(batch + (size_t)nb * NW, NW * 8);
            nb++;
            ngen++;
        } else if (!end && tag == 'C') {
            readall(&cptag, 4);
            cp = 1;
        }
        if (nb == B || cp || end) {
            int r0 = rank_;
#pragma omp parallel for schedule(dynamic, 8)
            for (int i = 0; i < nb; i++) reduce(batch + (size_t)i * NW, r0);
            for (int i = 0; i < nb; i++) {
                uint64_t *v = batch + (size_t)i * NW;
                int h = reduce(v, rank_);
                if (h >= 0 && rank_ < maxrank) {
                    memcpy(rows + (size_t)rank_ * NW, v, NW * 8);
                    pivrow[h] = rank_;
                    rank_++;
                }
            }
            nb = 0;
        }
        if (cp || end) {
            printf("CP %d gens %ld rank %d targets", cptag, ngen, rank_);
            for (int t = 0; t < nt; t++) {
                memcpy(tmp, tg + (size_t)t * NW, NW * 8);
                printf(" %d", reduce(tmp, rank_) < 0 ? 1 : 0);
            }
            printf("\n");
            fflush(stdout);
        }
        if (end) break;
    }
    return 0;
}
