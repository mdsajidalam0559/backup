// ISD-style search for consistent groups of banks (special-column systems, Session 7).
// rows: nrows x W uint64 words, bit N = rhs.  row_bank[i] = bank of row i (rows grouped by bank, contiguous).
// For random pivot sets of banks (eliminated), each other bank's rows are reduced to the free columns;
// banks whose affine solution sets share a point with >= need others form a consistent group.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define MAXW 8
#define MAXR 2048
#define MAXB 128
#define MAXF 40

static uint64_t rng_s;
static inline uint64_t rnd(void) { rng_s ^= rng_s << 13; rng_s ^= rng_s >> 7; rng_s ^= rng_s << 17; return rng_s; }
static inline int getbit(const uint64_t* r, int c) { return (r[c >> 6] >> (c & 63)) & 1; }

typedef struct { uint64_t key; int bank; } pt_t;
static int cmp_pt(const void* a, const void* b) {
    uint64_t x = ((const pt_t*)a)->key, y = ((const pt_t*)b)->key; return x < y ? -1 : x > y;
}

// returns number of groups written. out: groups as bank lists terminated by -1 (max_out ints total)
int isd(int N, int W, const uint64_t* rows, const int* bstart, const int* bcount, int nbanks,
        const int* allowed, const double* weight, int need_total, int maxpiv_rank, int iters, uint64_t seed,
        int* out, int max_out, int* stats) {
    rng_s = seed * 2654435761ULL + 88172645463325252ULL;
    static uint64_t piv[MAXR][MAXW]; static int pivcol[MAXR];
    static pt_t pts[1 << 20];
    int nout = 0, wpos = 0;
    int order[MAXB];
    for (int it = 0; it < iters; it++) {
        // weighted random order of allowed banks: key = -log(u)/w
        double key[MAXB]; int na = 0;
        for (int b = 0; b < nbanks; b++) if (allowed[b]) {
            double u = ((rnd() >> 11) + 1.0) / 9007199254740993.0;
            key[na] = -__builtin_log(u) / weight[b]; order[na++] = b;
        }
        for (int i = 1; i < na; i++) { double k = key[i]; int o = order[i]; int j = i - 1;
            while (j >= 0 && key[j] > k) { key[j + 1] = key[j]; order[j + 1] = order[j]; j--; }
            key[j + 1] = k; order[j + 1] = o; }
        // build pivot set
        int np = 0, rank = 0, inpiv[MAXB]; memset(inpiv, 0, sizeof(inpiv));
        int bi;
        for (bi = 0; bi < na && rank < maxpiv_rank; bi++) {
            int b = order[bi]; int save = rank; int bad = 0;
            for (int r = bstart[b]; r < bstart[b] + bcount[b]; r++) {
                uint64_t v[MAXW]; memcpy(v, rows + (size_t)r * W, W * 8);
                for (int p = 0; p < rank; p++) if (getbit(v, pivcol[p])) for (int w = 0; w < W; w++) v[w] ^= piv[p][w];
                int c = -1;
                for (int w = 0; w < W && c < 0; w++) {
                    uint64_t x = v[w]; if (w == N >> 6) x &= (N & 63) ? ((1ULL << (N & 63)) - 1) : 0; else if (w > N >> 6) x = 0;
                    if (x) c = w * 64 + __builtin_ctzll(x);
                }
                if (c < 0) { if (getbit(v, N)) { bad = 1; break; } continue; }
                // eliminate c from existing pivots (keep reduced)
                for (int p = 0; p < rank; p++) if (getbit(piv[p], c)) for (int w = 0; w < W; w++) piv[p][w] ^= v[w];
                memcpy(piv[rank], v, W * 8); pivcol[rank] = c; rank++;
            }
            if (bad) { rank = save; /* inconsistent: cannot undo elimination cheaply -> restart iteration */ np = -1; break; }
            inpiv[b] = 1; np++;
        }
        if (np < 0) { stats[1]++; continue; }
        stats[0]++;
        // free columns
        int isp[2048]; memset(isp, 0, sizeof(int) * (N + 1));
        for (int p = 0; p < rank; p++) isp[pivcol[p]] = 1;
        int fc[MAXF], nf = 0;
        // free columns that occur: scan rows of non-pivot banks after reduction (collect lazily)
        int fidx[2048]; for (int c = 0; c < N; c++) fidx[c] = -1;
        int npts = 0;
        int need = need_total - np;
        if (need < 1) need = 1;
        static uint64_t mm_all[MAXB][64]; static int rh_all[MAXB][64]; static int nr_all[MAXB]; int blist[MAXB], nbl = 0;
        for (int bj = 0; bj < na; bj++) {
            int b = order[bj]; if (inpiv[b]) continue;
            int nr = 0; int overflow = 0;
            for (int r = bstart[b]; r < bstart[b] + bcount[b]; r++) {
                uint64_t v[MAXW]; memcpy(v, rows + (size_t)r * W, W * 8);
                for (int p = 0; p < rank; p++) if (getbit(v, pivcol[p])) for (int w = 0; w < W; w++) v[w] ^= piv[p][w];
                uint64_t mm = 0;
                for (int w = 0; w < W; w++) {
                    uint64_t x = v[w]; if (w == N >> 6) x &= (N & 63) ? ((1ULL << (N & 63)) - 1) : 0; else if (w > N >> 6) x = 0;
                    while (x) { int c = w * 64 + __builtin_ctzll(x); x &= x - 1;
                        if (fidx[c] < 0) { if (nf >= 64) { overflow = 1; break; } fidx[c] = nf; fc[nf++] = c; }
                        mm |= 1ULL << fidx[c]; }
                }
                if (overflow) break;
                mm_all[nbl][nr] = mm; rh_all[nbl][nr] = getbit(v, N); nr++;
            }
            if (overflow) { stats[2]++; goto next_it; }
            nr_all[nbl] = nr; blist[nbl++] = b;
        }
        for (int q = 0; q < nbl; q++) {
            int b = blist[q], nr = nr_all[q]; uint64_t m[64]; int rh[64];
            memcpy(m, mm_all[q], nr * 8); memcpy(rh, rh_all[q], nr * sizeof(int));
            int pc[64], rk = 0;
            for (int i = 0; i < nr; i++) {
                for (int j = 0; j < rk; j++) if ((m[i] >> pc[j]) & 1) { m[i] ^= m[j]; rh[i] ^= rh[j]; }
                if (!m[i]) { if (rh[i]) { rk = -1; break; } continue; }
                int c = __builtin_ctzll(m[i]);
                for (int j = 0; j < rk; j++) if ((m[j] >> c) & 1) { m[j] ^= m[i]; rh[j] ^= rh[i]; }
                uint64_t tm = m[i]; int tr = rh[i]; m[i] = m[rk]; rh[i] = rh[rk]; m[rk] = tm; rh[rk] = tr; pc[rk] = c; rk++;
            }
            if (rk < 0) continue;
            uint64_t pivmask = 0; for (int j = 0; j < rk; j++) pivmask |= 1ULL << pc[j];
            uint64_t all = (nf >= 64) ? ~0ULL : ((1ULL << nf) - 1);
            uint64_t freem = all & ~pivmask; int nfree = __builtin_popcountll(freem);
            if (nfree > 12) { stats[3]++; continue; }
            int fl[64], nfl = 0; for (int c = 0; c < nf; c++) if ((freem >> c) & 1) fl[nfl++] = c;
            for (int s = 0; s < (1 << nfree); s++) {
                uint64_t y = 0; for (int t = 0; t < nfree; t++) if ((s >> t) & 1) y |= 1ULL << fl[t];
                for (int j = rk - 1; j >= 0; j--) { int val = rh[j] ^ (__builtin_popcountll(m[j] & y) & 1); if (val) y |= 1ULL << pc[j]; }
                if (npts < (1 << 20)) { pts[npts].key = y; pts[npts].bank = b; npts++; }
            }
        }
        // NOTE: points of banks reduced before all free columns were known are still valid (missing columns = 0 coefficient),
        // but their free-var enumeration did not include later columns -> treat later columns as must-be-zero for them (conservative).
        qsort(pts, npts, sizeof(pt_t), cmp_pt);
        for (int i = 0; i < npts;) {
            int j = i; while (j < npts && pts[j].key == pts[i].key) j++;
            if (j - i >= need) {
                stats[4]++;
                if (wpos + np + (j - i) + 1 < max_out) {
                    for (int bj = 0; bj < na; bj++) if (inpiv[order[bj]]) out[wpos++] = order[bj];
                    for (int t = i; t < j; t++) out[wpos++] = pts[t].bank;
                    out[wpos++] = -1; nout++;
                }
            }
            i = j;
        }
        next_it:;
    }
    return nout;
}
