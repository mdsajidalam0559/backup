// Batched ISD for consistent groups of (virtual) banks.  One thread = one random pivot set.
// Compiles as CUDA (CuPy RawKernel, define __CUDACC__) or as plain C (host loop) for testing.
// rows: nrows x W uint64 (bit N = rhs).  Virtual bank v: rows vstart[v] .. +vcount[v], real bank vreal[v].
// Real bank r: virtual ids rv[rstart[r] .. +rcnt[r]].  allowed[r], weight[r] (forced banks: weight >= 1e6).
// A thread picks real banks in weighted random order; for pivot banks it picks one random virtual each until
// rank >= maxrank; then every virtual bank of the other allowed real banks is reduced; its affine solution set
// (<= 2^MAXFREE points) is listed; points shared by >= need distinct real banks give a group.
// Output per group: [count, base virtuals..., run virtuals...] appended at out[atomic pos].
#ifndef __CUDACC__
#include <stdint.h>
#include <string.h>
#include <math.h>
#define DEV static
#define GLOBAL
#else
typedef unsigned long long uint64_t;
typedef unsigned int uint32_t;
#define DEV __device__
#define __builtin_ctzll(x) (__ffsll((long long)(x)) - 1)
#define __builtin_popcountll(x) __popcll(x)
#define GLOBAL extern "C" __global__
#endif

#define W 5
#define MAXPIV 264
#define MAXREAL 80
#define MAXPTS 384
#define MAXFREE 5
#define MAXDF 62

DEV inline int gb(const uint64_t* r, int c) { return (int)((r[c >> 6] >> (c & 63)) & 1ULL); }
DEV inline uint64_t xs(uint64_t* s) { uint64_t x = *s; x ^= x << 13; x ^= x >> 7; x ^= x << 17; *s = x; return x; }

DEV void isd_one(uint64_t tid, int N, const uint64_t* rows, const int* vstart, const int* vcount, const int* vreal,
                 const int* rstart, const int* rcnt, const int* rv, int nreal, const int* allowed, const float* weight,
                 int need, int maxrank, uint64_t seed, int* out, int outcap, int* outpos, int* stats) {
    uint64_t s = seed * 0x9E3779B97F4A7C15ULL ^ (tid + 1) * 0xD1B54A32D192ED03ULL; if (!s) s = 1;
    for (int i = 0; i < 8; i++) xs(&s);
    float key[MAXREAL]; int ord[MAXREAL]; int na = 0;
    for (int r = 0; r < nreal; r++) if (allowed[r]) {
        float u = ((xs(&s) >> 40) + 1.0f) / 16777217.0f;
        key[na] = -logf(u) / weight[r]; ord[na++] = r;
    }
    for (int i = 1; i < na; i++) { float k = key[i]; int o = ord[i]; int j = i - 1;
        while (j >= 0 && key[j] > k) { key[j + 1] = key[j]; ord[j + 1] = ord[j]; j--; } key[j + 1] = k; ord[j + 1] = o; }
    uint64_t piv[MAXPIV][W]; short pivcol[MAXPIV]; int rank = 0;
    int basev[MAXREAL]; int nb = 0; int inpiv[MAXREAL]; for (int i = 0; i < nreal; i++) inpiv[i] = 0;
    uint64_t lastmask = (N & 63) ? ((1ULL << (N & 63)) - 1) : ~0ULL; int lastw = (N - 1) >> 6;
    int bi;
    for (bi = 0; bi < na && rank < maxrank; bi++) {
        int r = ord[bi];
        int v = rv[rstart[r] + (int)(xs(&s) % (uint64_t)rcnt[r])];
        for (int q = vstart[v]; q < vstart[v] + vcount[v]; q++) {
            uint64_t x[W]; for (int w = 0; w < W; w++) x[w] = rows[(size_t)q * W + w];
            for (int p = 0; p < rank; p++) if (gb(x, pivcol[p])) for (int w = 0; w < W; w++) x[w] ^= piv[p][w];
            int c = -1;
            for (int w = 0; w <= lastw && c < 0; w++) { uint64_t y = x[w]; if (w == lastw) y &= lastmask; if (y) c = w * 64 + __builtin_ctzll(y); }
            if (c < 0) { if (gb(x, N)) { stats[1]++; return; } continue; }
            for (int p = 0; p < rank; p++) if (gb(piv[p], c)) for (int w = 0; w < W; w++) piv[p][w] ^= x[w];
            if (rank >= MAXPIV) return;
            for (int w = 0; w < W; w++) piv[rank][w] = x[w]; pivcol[rank] = (short)c; rank++;
        }
        inpiv[r] = 1; basev[nb++] = v;
    }
    // free column index map
    signed char fidx[320]; int nf = 0;
    for (int c = 0; c < N; c++) fidx[c] = -1;
    for (int p = 0; p < rank; p++) fidx[pivcol[p]] = -2;
    for (int c = 0; c < N; c++) if (fidx[c] == -1) { if (nf >= MAXDF) { stats[2]++; return; } fidx[c] = (signed char)nf++; }
    uint64_t pk[MAXPTS]; short pb[MAXPTS]; int np = 0;
    int needx = need - nb; if (needx < 1) needx = 1;
    for (int bj = bi; bj < na; bj++) {
        int r = ord[bj];
        for (int t = 0; t < rcnt[r]; t++) {
            int v = rv[rstart[r] + t];
            uint64_t m[24]; int rh[24]; int nr = 0;
            for (int q = vstart[v]; q < vstart[v] + vcount[v] && nr < 24; q++) {
                uint64_t x[W]; for (int w = 0; w < W; w++) x[w] = rows[(size_t)q * W + w];
                for (int p = 0; p < rank; p++) if (gb(x, pivcol[p])) for (int w = 0; w < W; w++) x[w] ^= piv[p][w];
                uint64_t mm = 0;
                for (int w = 0; w <= lastw; w++) { uint64_t y = x[w]; if (w == lastw) y &= lastmask;
                    while (y) { int c = w * 64 + __builtin_ctzll(y); y &= y - 1; mm |= 1ULL << fidx[c]; } }
                m[nr] = mm; rh[nr] = gb(x, N); nr++;
            }
            int pc[24], rk = 0, bad = 0;
            for (int i = 0; i < nr; i++) {
                for (int j = 0; j < rk; j++) if ((m[i] >> pc[j]) & 1) { m[i] ^= m[j]; rh[i] ^= rh[j]; }
                if (!m[i]) { if (rh[i]) { bad = 1; break; } continue; }
                int c = __builtin_ctzll(m[i]);
                for (int j = 0; j < rk; j++) if ((m[j] >> c) & 1) { m[j] ^= m[i]; rh[j] ^= rh[i]; }
                uint64_t tm = m[i]; int tr = rh[i]; m[i] = m[rk]; rh[i] = rh[rk]; m[rk] = tm; rh[rk] = tr; pc[rk] = c; rk++;
            }
            if (bad) continue;
            int nfree = nf - rk;
            if (nfree > MAXFREE) { stats[3]++; continue; }
            uint64_t pivm = 0; for (int j = 0; j < rk; j++) pivm |= 1ULL << pc[j];
            int fl[MAXDF], nfl = 0; for (int c = 0; c < nf; c++) if (!((pivm >> c) & 1)) fl[nfl++] = c;
            for (int z = 0; z < (1 << nfree); z++) {
                uint64_t y = 0; for (int e = 0; e < nfree; e++) if ((z >> e) & 1) y |= 1ULL << fl[e];
                for (int j = rk - 1; j >= 0; j--) { int val = rh[j] ^ (__builtin_popcountll(m[j] & y & ~(1ULL << pc[j])) & 1); if (val) y |= 1ULL << pc[j]; }
                if (np < MAXPTS) { pk[np] = y; pb[np] = (short)v; np++; } else stats[4]++;
            }
        }
    }
    // insertion sort points
    for (int i = 1; i < np; i++) { uint64_t k = pk[i]; short b = pb[i]; int j = i - 1;
        while (j >= 0 && pk[j] > k) { pk[j + 1] = pk[j]; pb[j + 1] = pb[j]; j--; } pk[j + 1] = k; pb[j + 1] = b; }
    for (int i = 0; i < np;) {
        int j = i; while (j < np && pk[j] == pk[i]) j++;
        // distinct real banks in run
        int nd = 0, lastr[MAXREAL]; int vs[MAXREAL];
        for (int t = i; t < j; t++) { int rr = vreal[pb[t]]; int dup = 0; for (int e = 0; e < nd; e++) if (lastr[e] == rr) dup = 1;
            if (!dup && nd < MAXREAL) { lastr[nd] = rr; vs[nd] = pb[t]; nd++; } }
        if (nd >= needx) {
            stats[5]++;
            int len = 1 + nb + nd;
#ifdef __CUDACC__
            int pos = atomicAdd(outpos, len);
#else
            int pos = *outpos; *outpos += len;
#endif
            if (pos + len <= outcap) {
                out[pos] = nb + nd; for (int e = 0; e < nb; e++) out[pos + 1 + e] = basev[e];
                for (int e = 0; e < nd; e++) out[pos + 1 + nb + e] = vs[e];
            }
        }
        i = j;
    }
    stats[0]++;
}

GLOBAL void isd_batch(int nthreads, uint64_t tid0, int N, const uint64_t* rows, const int* vstart, const int* vcount, const int* vreal,
                      const int* rstart, const int* rcnt, const int* rv, int nreal, const int* allowed, const float* weight,
                      int need, int maxrank, uint64_t seed, int* out, int outcap, int* outpos, int* stats) {
#ifdef __CUDACC__
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= nthreads) return;
    int st[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    isd_one(tid0 + t, N, rows, vstart, vcount, vreal, rstart, rcnt, rv, nreal, allowed, weight, need, maxrank, seed, out, outcap, outpos, st);
    for (int i = 0; i < 8; i++) if (st[i]) atomicAdd(&stats[i], st[i]);
#else
    for (int t = 0; t < nthreads; t++)
        isd_one(tid0 + t, N, rows, vstart, vcount, vreal, rstart, rcnt, rv, nreal, allowed, weight, need, maxrank, seed, out, outcap, outpos, stats);
#endif
}
