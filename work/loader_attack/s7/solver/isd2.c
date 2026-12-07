// Two-level ISD (Session 7).  Host: base_reduce eliminates a base set of virtual banks and reduces every other
// virtual bank's rows to 64-bit words (bits 0..D0-1 = free-column coefficients, bit 63 = rhs).
// Device (or host loop): pair_trial: one thread = (base, virtual i, virtual j): eliminate i, j in the reduced space,
// solve every other virtual bank, list its solution points, report points shared by >= need distinct real banks.
#ifndef __CUDACC__
#include <stdint.h>
#include <string.h>
#define DEV static
#define GLOBAL
#define POPC(x) __builtin_popcountll(x)
#define CTZ(x) __builtin_ctzll(x)
#else
typedef unsigned long long uint64_t;
#define DEV __device__
#define GLOBAL extern "C" __global__
#define POPC(x) __popcll(x)
#define CTZ(x) (__ffsll((long long)(x)) - 1)
#endif
#define RHS (1ULL << 63)
#define MAXW 5
#define MAXPTS 1024
#define MAXFREE 8
#define MAXRB 128

#ifndef __CUDACC__
// rows: nrows x MAXW words (bit N = rhs). base: list of virtual ids. cand: list of candidate virtual ids (to reduce).
// out_rows: for each cand c (in order) its reduced rows; out_start/out_cnt per cand. returns D0 (free columns) or -1 (inconsistent / too many).
int base_reduce(int N, const uint64_t* rows, const int* vstart, const int* vcount, const int* base, int nbase,
                const int* cand, int ncand, uint64_t* out_rows, int* out_start, int* out_cnt, int maxD0) {
    static uint64_t piv[400][MAXW]; static int pivcol[400]; int rank = 0;
    uint64_t lastmask = (N & 63) ? ((1ULL << (N & 63)) - 1) : ~0ULL; int lastw = (N - 1) >> 6;
    for (int bi = 0; bi < nbase; bi++) {
        int v = base[bi];
        for (int q = vstart[v]; q < vstart[v] + vcount[v]; q++) {
            uint64_t x[MAXW]; for (int w = 0; w < MAXW; w++) x[w] = rows[(size_t)q * MAXW + w];
            for (int p = 0; p < rank; p++) if ((x[pivcol[p] >> 6] >> (pivcol[p] & 63)) & 1) for (int w = 0; w < MAXW; w++) x[w] ^= piv[p][w];
            int c = -1;
            for (int w = 0; w <= lastw && c < 0; w++) { uint64_t y = x[w]; if (w == lastw) y &= lastmask; if (y) c = w * 64 + CTZ(y); }
            if (c < 0) { if ((x[N >> 6] >> (N & 63)) & 1) return -1; continue; }
            for (int p = 0; p < rank; p++) if ((piv[p][c >> 6] >> (c & 63)) & 1) for (int w = 0; w < MAXW; w++) piv[p][w] ^= x[w];
            for (int w = 0; w < MAXW; w++) piv[rank][w] = x[w]; pivcol[rank++] = c;
        }
    }
    int fidx[320]; int nf = 0;
    for (int c = 0; c < N; c++) fidx[c] = -1;
    for (int p = 0; p < rank; p++) fidx[pivcol[p]] = -2;
    for (int c = 0; c < N; c++) if (fidx[c] == -1) fidx[c] = nf++;
    if (nf > maxD0) return -2;
    int pos = 0;
    for (int ci = 0; ci < ncand; ci++) {
        int v = cand[ci]; out_start[ci] = pos;
        for (int q = vstart[v]; q < vstart[v] + vcount[v]; q++) {
            uint64_t x[MAXW]; for (int w = 0; w < MAXW; w++) x[w] = rows[(size_t)q * MAXW + w];
            for (int p = 0; p < rank; p++) if ((x[pivcol[p] >> 6] >> (pivcol[p] & 63)) & 1) for (int w = 0; w < MAXW; w++) x[w] ^= piv[p][w];
            uint64_t m = 0;
            for (int w = 0; w <= lastw; w++) { uint64_t y = x[w]; if (w == lastw) y &= lastmask; while (y) { int c = w * 64 + CTZ(y); y &= y - 1; m |= 1ULL << fidx[c]; } }
            if ((x[N >> 6] >> (N & 63)) & 1) m |= RHS;
            if (m) out_rows[pos++] = m;          // drop 0=0 rows
        }
        out_cnt[ci] = pos - out_start[ci];
    }
    return nf;
}
#endif

// trials: ntr x 3 ints (base index, local cand i, local cand j). Per base b: cand range [cb0[b], cb0[b]+cbn[b]) into global cand arrays
// (crow_start, crow_cnt index into rows64; creal = real id).  need: distinct real banks required among the run.
DEV void trial(int t, const int* trials, const int* cb0, const int* cbn, const int* creal, const int* crow_start, const int* crow_cnt,
               const uint64_t* rows64, int need, int* out, int outcap, int* outpos, int* stats) {
    int b = trials[3 * t], li = trials[3 * t + 1], lj = trials[3 * t + 2];
    int c0 = cb0[b], cn = cbn[b];
    uint64_t pv[64]; int pc[64]; int rk = 0;
    int pair[2] = {c0 + li, c0 + lj};
    for (int e = 0; e < 2; e++) {
        int c = pair[e];
        for (int q = crow_start[c]; q < crow_start[c] + crow_cnt[c]; q++) {
            uint64_t x = rows64[q];
            for (int p = 0; p < rk; p++) if ((x >> pc[p]) & 1) x ^= pv[p];
            uint64_t co = x & ~RHS;
            if (!co) { if (x & RHS) { stats[1]++; return; } continue; }
            int col = CTZ(co);
            for (int p = 0; p < rk; p++) if ((pv[p] >> col) & 1) pv[p] ^= x;
            pv[rk] = x; pc[rk] = col; rk++;
        }
    }
    uint64_t pivm = 0; for (int p = 0; p < rk; p++) pivm |= 1ULL << pc[p];
    uint64_t pk[MAXPTS]; short pb[MAXPTS]; int np = 0;
    int ri = creal[pair[0]], rj = creal[pair[1]];
    for (int c = c0; c < c0 + cn; c++) {
        int rc = creal[c]; if (rc == ri || rc == rj) continue;
        uint64_t m[32]; int nr = 0;
        for (int q = crow_start[c]; q < crow_start[c] + crow_cnt[c] && nr < 32; q++) {
            uint64_t x = rows64[q];
            for (int p = 0; p < rk; p++) if ((x >> pc[p]) & 1) x ^= pv[p];
            m[nr++] = x;
        }
        int bpc[32], brk = 0, bad = 0;
        for (int i = 0; i < nr; i++) {
            uint64_t x = m[i];
            for (int j = 0; j < brk; j++) if ((x >> bpc[j]) & 1) x ^= m[j];
            uint64_t co = x & ~RHS;
            if (!co) { if (x & RHS) { bad = 1; break; } continue; }
            int col = CTZ(co);
            for (int j = 0; j < brk; j++) if ((m[j] >> col) & 1) m[j] ^= x;
            m[brk] = x; bpc[brk] = col; brk++;
        }
        if (bad) continue;
        // free columns of this bank = all non-pair-pivot columns that are not bank pivots, restricted to columns 0..62
        uint64_t used = pivm; for (int j = 0; j < brk; j++) used |= 1ULL << bpc[j];
        uint64_t allc = ~RHS; // columns 0..62
        uint64_t fr = allc & ~used;
        // restrict free columns to those that actually exist: caller guarantees columns >= D0 never appear; we key on all
        // columns < 63 but non-existing columns stay 0 (they are free here; avoid enumerating them)
        fr &= stats[7] ? (((uint64_t)1 << stats[7]) - 1) : 0; // stats[7] = D0 (passed in)
        int nfree = POPC(fr);
        if (nfree > MAXFREE) { stats[3]++; continue; }
        int fl[64], nfl = 0; uint64_t tmp = fr; while (tmp) { fl[nfl++] = CTZ(tmp); tmp &= tmp - 1; }
        for (int z = 0; z < (1 << nfree); z++) {
            uint64_t y = 0; for (int e = 0; e < nfree; e++) if ((z >> e) & 1) y |= 1ULL << fl[e];
            for (int j = brk - 1; j >= 0; j--) { int val = (int)((m[j] >> 63) & 1) ^ (POPC(m[j] & y & ~(1ULL << bpc[j]) & ~RHS) & 1); if (val) y |= 1ULL << bpc[j]; }
            uint64_t key = y & ~pivm;      // point = values of the non-pair-pivot columns
            if (np < MAXPTS) { pk[np] = key; pb[np] = (short)(c - c0); np++; } else stats[4]++;
        }
    }
    for (int i = 1; i < np; i++) { uint64_t k = pk[i]; short bb = pb[i]; int j = i - 1;
        while (j >= 0 && pk[j] > k) { pk[j + 1] = pk[j]; pb[j + 1] = pb[j]; j--; } pk[j + 1] = k; pb[j + 1] = bb; }
    for (int i = 0; i < np;) {
        int j = i; while (j < np && pk[j] == pk[i]) j++;
        int nd = 0; int rl[MAXRB]; int vs[MAXRB];
        for (int s = i; s < j; s++) { int rr = creal[c0 + pb[s]]; int dup = 0; for (int e = 0; e < nd; e++) if (rl[e] == rr) dup = 1;
            if (!dup && nd < MAXRB) { rl[nd] = rr; vs[nd] = pb[s]; nd++; } }
        if (nd >= need) {
            stats[5]++;
            int len = 4 + nd;
#ifdef __CUDACC__
            int pos = atomicAdd(outpos, len);
#else
            int pos = *outpos; *outpos += len;
#endif
            if (pos + len <= outcap) { out[pos] = nd; out[pos + 1] = b; out[pos + 2] = li; out[pos + 3] = lj; for (int e = 0; e < nd; e++) out[pos + 4 + e] = vs[e]; }
        }
        i = j;
    }
    stats[0]++;
}
GLOBAL void pair_trials(int ntr, const int* trials, const int* cb0, const int* cbn, const int* creal, const int* crow_start, const int* crow_cnt,
                        const uint64_t* rows64, const int* D0s, int need, int* out, int outcap, int* outpos, int* stats) {
#ifdef __CUDACC__
    int t = blockIdx.x * blockDim.x + threadIdx.x; if (t >= ntr) return;
    int st[8] = {0, 0, 0, 0, 0, 0, 0, 0}; st[7] = D0s[trials[3 * t]];
    trial(t, trials, cb0, cbn, creal, crow_start, crow_cnt, rows64, need, out, outcap, outpos, st);
    for (int i = 0; i < 7; i++) if (st[i]) atomicAdd(&stats[i], st[i]);
#else
    for (int t = 0; t < ntr; t++) { int s7 = stats[7]; stats[7] = D0s[trials[3 * t]];
        trial(t, trials, cb0, cbn, creal, crow_start, crow_cnt, rows64, need, out, outcap, outpos, stats); stats[7] = s7; }
#endif
}
