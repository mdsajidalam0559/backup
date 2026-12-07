// kmbsim: bit-sliced value+phase simulator reading kickmix .kmb directly (mmap, no decode copy).
// Semantics checked against kickmix: HMR q b -> b = random r, phase ^= r & q, q = 0; CSWAP c a b;
// conditioned ops act only on active shots; Toffoli-like ops (CCX, CCZ, CSWAP) are counted as executed when active.
//
// Usage: kmbsim CIRCUIT.kmb INPUTS.bin OUT.bin [threads] [seed]
//   INPUTS.bin (gen_inputs.py): int32 nb, W, niq, nib; qids; bids; per batch qwords[niq][W], bwords[nib][W], phase[W]
//   OUT.bin: int64 ntoff, uint64 exec[ntoff], uint64 fire[ntoff], int64 opidx[ntoff], int64 nshots,
//            uint64 value_err, uint64 phase_err, then uint64 per-batch (value_err|phase_err) failing shot mask words
//            are printed to stderr as "FAIL batch shot kind".
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define IDM 0x1FFFFFFFu
static const uint8_t *OPS; static size_t NOPS;
static const uint32_t *Q3[3], *Q2[2], *Q1, *BT, *CD;
static uint32_t NQ, NB;
static size_t NTOFF;
static int64_t *TOFF_OP;
static int W, NBATCH, NIQ, NIB;
static int32_t *QIDS, *BIDS;
static const char *INPATH;
static uint64_t SEED;
static int NTHR;
static long HDR_BYTES; static size_t BATCH_WORDS;
static int64_t STOP_AT = -1;
static int NPAIR = 0; static int64_t PT1[16], PT2[16]; static int PQ1[16], PQ2[16]; static uint64_t PMIS[16], PONE[16];
static int64_t ZCHK_OP = -1; static int ZQ[64], NZQ = 0; static uint64_t ZBAD = 0, ZACT = 0; static int64_t ZCOND = -1;  // optional: stop after this many ops (prefix sim)

// PSIM_PROBE="op:q,q,q;op:q,..." dumps per-shot qubit values (state just before op executes) to PSIM_PROBE_OUT.
// Layout: per batch, for each probe in order, for each listed qubit, W uint64 words. Batch b at offset b*PB_BYTES.
static int NPROBE = 0; static int64_t PRB_OP[64]; static int PRB_N[64]; static int PRB_Q[64][128]; static int PRB_FD = -1; static size_t PB_WORDS = 0;
// PSIM_GEN="dist" | "k:20,21,..." : generate shots in C (verifier distribution / uniform over listed k) instead of reading
// batches from INPUTS.bin (which then only supplies the header). PSIM_NBATCH batches. PSIM_META_OUT: per batch k[u8 x S], pos[i16 x S x 35], val[i16 x S x 35].
static int GEN = 0; static int GEN_NK = 0; static int GEN_K[64]; static double WPC[37]; static int32_t ALOG[4095], LOGT[4096]; static int META_FD = -1;
static inline uint64_t smx(uint64_t *x) { uint64_t z = (*x += 0x9E3779B97F4A7C15ull); z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return z ^ (z >> 31); }
static void gen_batch(int bt, uint64_t *buf, uint8_t *mk, int16_t *mpos, int16_t *mval) {
    int S = W * 64; memset(buf, 0, BATCH_WORDS * 8);
    uint64_t *qin = buf, *bin = buf + (size_t)NIQ * W, *pexp = buf + (size_t)(NIQ + NIB) * W;
    uint64_t st = SEED * 1000003ull + (uint64_t)bt * 7919ull + 17; smx(&st);
    for (size_t i = 0; i < (size_t)NIB * W; i++) bin[i] = smx(&st);
    for (int s = 0; s < S; s++) {
        int w = s >> 6, sb = s & 63; int k;
        if (GEN == 1) { double u = (smx(&st) >> 11) * (1.0 / 9007199254740992.0); k = 0; while (k < 35 && u >= WPC[k + 1]) k++; }
        else k = GEN_K[smx(&st) % GEN_NK];
        int pos[35], val[35];
        if (k == 99) { for (int i = 1; i <= 70; i++) for (int b = 0; b < 12; b++) if (smx(&st) & 1) qin[((size_t)(i - 1) * 12 + b) * W + w] |= 1ull << sb; if (mk) mk[s] = 99; continue; }
        for (int j = 0; j < k; j++) { int p, dup; do { p = smx(&st) % 4095; dup = 0; for (int i = 0; i < j; i++) dup |= pos[i] == p; } while (dup); pos[j] = p; val[j] = 1 + smx(&st) % 4095; }
        int par = 0;
        for (int j = 0; j < k; j++) { int mb = 0; for (int b = 0; b < 12; b++) mb |= (int)((bin[((size_t)pos[j] * 12 + b) * W + w] >> sb) & 1) << b; par ^= __builtin_popcount(mb & val[j]) & 1; }
        if (par) pexp[w] |= 1ull << sb;
        for (int i = 1; i <= 70; i++) { int syn = 0; for (int j = 0; j < k; j++) syn ^= ALOG[(LOGT[val[j]] + (int64_t)i * pos[j]) % 4095];
            for (int b = 0; b < 12; b++) if ((syn >> b) & 1) qin[((size_t)(i - 1) * 12 + b) * W + w] |= 1ull << sb; }
        if (mk) { mk[s] = k; for (int j = 0; j < 35; j++) { mpos[(size_t)s * 35 + j] = j < k ? pos[j] : -1; mval[(size_t)s * 35 + j] = j < k ? val[j] : 0; } }
    }
}
static int64_t *CK = 0; static size_t NCK = 0; static FILE *CKO = 0;
static void analyze(int64_t k, int depth, const uint64_t *Q) {
    if (getenv("WSIM_DUMP")) { int64_t kk = k; fwrite(&kk, 8, 1, CKO); fwrite(Q, 8, (size_t)NQ * W, CKO); return; }
    // rows: const (index NQ) then wires 0..NQ-1; W words data + AW words augment
    int n = NQ + 1, AW = (n + 63) / 64, RW = W + AW;
    static uint64_t *M = 0; static int *piv = 0; if (!M) { M = malloc((size_t)n * RW * 8); piv = malloc(n * sizeof(int)); }
    int np = 0, rank = 0; int nz = 0; static int zl[2048]; int nd = 0; uint64_t red[16] = {0}, zer[16] = {0};
    static int pr[1024]; // pivot row indices
    for (int r = 0; r < n; r++) {
        uint64_t *row = M + (size_t)r * RW; int id = r == 0 ? NQ : r - 1;
        if (id == (int)NQ) for (int w = 0; w < W; w++) row[w] = ~0ull; else memcpy(row, Q + (size_t)id * W, W * 8);
        memset(row + W, 0, AW * 8); row[W + id / 64] |= 1ull << (id % 64);
        if (id != (int)NQ) { uint64_t a = 0; for (int w = 0; w < W; w++) a |= row[w]; if (!a) { zer[id / 64] |= 1ull << (id % 64); zl[nz++] = id; continue; } }
        for (int j = 0; j < np; j++) { int b = piv[j]; if ((row[b >> 6] >> (b & 63)) & 1) { const uint64_t *pv = M + (size_t)pr[j] * RW; for (int w = 0; w < RW; w++) row[w] ^= pv[w]; } }
        int b = -1; for (int w = 0; w < W; w++) if (row[w]) { b = w * 64 + __builtin_ctzll(row[w]); break; }
        if (b >= 0) { piv[np] = b; pr[np] = r; np++; rank++; }
        else { for (int x = 0; x < AW; x++) red[x] |= row[W + x]; nd++; if (getenv("WSIM_TXT") && nd <= 64) { fprintf(CKO, "D %lld", (long long)k); for (int x = 0; x < n; x++) if ((row[W + x / 64] >> (x % 64)) & 1) { if (x == (int)NQ) fprintf(CKO, " c"); else fprintf(CKO, " %d", x); } fprintf(CKO, "\n"); } }
    }
    if (!getenv("WSIM_TXT")) { int64_t kk = k; int32_t hh[2] = {rank, depth}; fwrite(&kk, 8, 1, CKO); fwrite(hh, 4, 2, CKO); fwrite(red, 8, 16, CKO); fwrite(zer, 8, 16, CKO); return; }
    fprintf(CKO, "CK %lld depth %d rank %d nzero %d ndep %d Z", (long long)k, depth, rank, nz, nd);
    for (int i = 0; i < nz; i++) fprintf(CKO, " %d", zl[i]); fprintf(CKO, "\n");
}
// LINCOV: candidates (w, s, c1, r) int64 x4 sorted by s; grid G. Snapshot w at s; test at grid points gc<=c1, gr<=r.
static int64_t (*LC)[4] = 0; static long NLC = 0; static int64_t LG = 2000; static uint64_t *LSNAP = 0; static uint8_t *LRES = 0;
static long *LTEST = 0; static long NLT = 0; static long *LTOFF = 0; static int64_t LGMIN = 0, LGN = 0;
static void lc_test(int64_t g, const uint64_t *Q) {
    long gi = (g - LGMIN) / LG; if (gi < 0 || gi >= LGN) return; long a = LTOFF[gi], b = LTOFF[gi + 1]; if (a == b) return;
    int n = NQ + 1, AW = (n + 63) / 64, RW = W + AW;
    static uint64_t *M = 0; static int *piv = 0; static int *pr = 0; if (!M) { M = malloc((size_t)n * RW * 8); piv = malloc(n * sizeof(int)); pr = malloc(n * sizeof(int)); }
    int np = 0;
    for (int r = 0; r < n; r++) { uint64_t *row = M + (size_t)r * RW; int id = r == 0 ? (int)NQ : r - 1;
        if (id == (int)NQ) for (int w = 0; w < W; w++) row[w] = ~0ull; else memcpy(row, Q + (size_t)id * W, W * 8);
        memset(row + W, 0, AW * 8); row[W + id / 64] |= 1ull << (id % 64);
        for (int j = 0; j < np; j++) { int bb = piv[j]; if ((row[bb >> 6] >> (bb & 63)) & 1) { const uint64_t *pv = M + (size_t)pr[j] * RW; for (int w = 0; w < RW; w++) row[w] ^= pv[w]; } }
        int bb = -1; for (int w = 0; w < W; w++) if (row[w]) { bb = w * 64 + __builtin_ctzll(row[w]); break; }
        if (bb >= 0) { piv[np] = bb; pr[np] = r; np++; } }
    uint64_t v[64 + 16];
    for (long t = a; t < b; t++) { long code = LTEST[t]; long ci = code >> 1; int kind = code & 1; int wq = (int)LC[ci][0];
        memcpy(v, getenv("LINCOV_CUR") ? Q + (size_t)wq * W : LSNAP + (size_t)ci * W, W * 8); memset(v + W, 0, AW * 8);
        for (int j = 0; j < np; j++) { int bb = piv[j]; if ((v[bb >> 6] >> (bb & 63)) & 1) { const uint64_t *pv = M + (size_t)pr[j] * RW; for (int w = 0; w < RW; w++) v[w] ^= pv[w]; } }
        int z = 1; for (int w = 0; w < W; w++) if (v[w]) z = 0;
        if (z && !((v[W + wq / 64] >> (wq % 64)) & 1)) LRES[ci] |= 1 << kind; }
}
static uint16_t *WP = 0; static const char *WP_PATH = 0;
static size_t NHMR = 0; static int64_t *HMR_OP;
// PSIM_ZMAP="start:end:step": per checkpoint op (state before op), per qubit, OR over all shots (1 = nonzero on some shot);
// also depth. Output PSIM_ZMAP_OUT: int64 ncp, start, step, then uint8 depth[ncp], uint8 any[ncp][NQ].
static int64_t ZM_S = -1, ZM_E = -1, ZM_STEP = 1; static size_t ZM_N = 0; static uint8_t *ZM_ANY, *ZM_DEP;
typedef struct { int tid; uint64_t *hone, *hact; uint64_t *exec, *fire; uint64_t verr, perr, nshots; } Th;
static pthread_mutex_t MU = PTHREAD_MUTEX_INITIALIZER;

static void *worker(void *arg) {
    Th *t = arg;
    FILE *fi = fopen(INPATH, "rb");
    uint64_t *Q = malloc((size_t)NQ * W * 8), *B = malloc((size_t)NB * W * 8), *P = malloc(W * 8);
    uint64_t *buf = malloc(BATCH_WORDS * 8);
    char *isin = calloc(NQ, 1); for (int i = 0; i < NIQ; i++) isin[QIDS[i]] = 1;
    enum { MAXD = 512 };
    uint64_t *stack = malloc((size_t)(MAXD + 1) * W * 8), *tmp = malloc(W * 8), *psnap = malloc((size_t)16 * W * 8);
    uint64_t *pbuf = calloc(PB_WORDS + 1, 8);
    uint64_t rs = (SEED + 0x1234567ull * (t->tid + 1)) * 0x9E3779B97F4A7C15ull + 1;
    for (int bt = t->tid; bt < NBATCH; bt += NTHR) {
        if (GEN) { int S = W * 64; size_t mb = (size_t)S * (1 + 35 * 4);
            uint8_t *meta = META_FD >= 0 ? malloc(mb) : 0;
            gen_batch(bt, buf, meta, meta ? (int16_t *)(meta + S) : 0, meta ? (int16_t *)(meta + S + (size_t)S * 70) : 0);
            if (meta) { if (pwrite(META_FD, meta, mb, (off_t)bt * mb) != (ssize_t)mb) exit(7); free(meta); } }
        else {
        fseek(fi, HDR_BYTES + (long)bt * BATCH_WORDS * 8, SEEK_SET);
        if (fread(buf, 8, BATCH_WORDS, fi) != BATCH_WORDS) { fprintf(stderr, "short read\n"); exit(3); } }
        if (getenv("WSIM_SAMECL")) { uint64_t *bb = buf + (size_t)NIQ * W; for (int i = 0; i < NIB; i++) { uint64_t v = (bb[(size_t)i * W] & 1) ? ~0ull : 0; for (int w = 0; w < W; w++) bb[(size_t)i * W + w] = v; } }
        const uint64_t *qin = buf, *bin = buf + (size_t)NIQ * W, *pexp = buf + (size_t)(NIQ + NIB) * W;
        memset(Q, 0, (size_t)NQ * W * 8); memset(B, 0, (size_t)NB * W * 8); memset(P, 0, W * 8);
        for (int i = 0; i < NIQ; i++) memcpy(Q + (size_t)QIDS[i] * W, qin + (size_t)i * W, W * 8);
        for (int i = 0; i < NIB; i++) memcpy(B + (size_t)BIDS[i] * W, bin + (size_t)i * W, W * 8);
        int depth = 0; uint64_t *cur = stack; for (int w = 0; w < W; w++) cur[w] = ~0ull;
        size_t i3 = 0, i2 = 0, i1 = 0, ib = 0, ic = 0, ti = 0, hi = 0;
        size_t nops = STOP_AT >= 0 ? (size_t)STOP_AT : NOPS;
        uint8_t *nzf = calloc(NQ, 1); int live = 0; for (uint32_t q = 0; q < NQ; q++) { uint64_t a = 0; for (int w = 0; w < W; w++) a |= Q[(size_t)q * W + w]; nzf[q] = a != 0; live += nzf[q]; }
        size_t pi3 = 0, pi2 = 0, pi1 = 0;
        for (size_t k = 0; k < nops; k++) {
            if ((int64_t)k == ZCHK_OP) { uint64_t bad = 0, act = 0; for (int w = 0; w < W; w++) { uint64_t any = 0; for (int i = 0; i < NZQ; i++) any |= Q[(size_t)ZQ[i] * W + w];
                    uint64_t cm = ZCOND >= 0 ? B[(size_t)ZCOND * W + w] : ~0ull; bad += __builtin_popcountll(any & cm); act += __builtin_popcountll(cm); }
                pthread_mutex_lock(&MU); ZBAD += bad; ZACT += act; pthread_mutex_unlock(&MU); }
            if (ZM_S >= 0 && (int64_t)k >= ZM_S && (int64_t)k < ZM_E && ((int64_t)k - ZM_S) % ZM_STEP == 0) {
                size_t cp = ((int64_t)k - ZM_S) / ZM_STEP; uint8_t loc[1024];
                for (uint32_t q = 0; q < NQ; q++) { uint64_t acc = 0; const uint64_t *qq = Q + (size_t)q * W; for (int w = 0; w < W; w++) acc |= qq[w]; loc[q] = acc != 0; }
                pthread_mutex_lock(&MU); for (uint32_t q = 0; q < NQ; q++) ZM_ANY[cp * NQ + q] |= loc[q]; ZM_DEP[cp] = depth; pthread_mutex_unlock(&MU); }
            for (int pr = 0; pr < NPROBE; pr++) if ((int64_t)k == PRB_OP[pr]) {
                size_t off = 0; for (int r = 0; r < pr; r++) off += (size_t)PRB_N[r] * W;
                for (int j = 0; j < PRB_N[pr]; j++) memcpy(pbuf + off + (size_t)j * W, Q + (size_t)PRB_Q[pr][j] * W, W * 8);
            }
            for (int pi = 0; pi < NPAIR; pi++) {
                if ((int64_t)k == PT1[pi]) memcpy(psnap + (size_t)pi * W, Q + (size_t)PQ1[pi] * W, W * 8);
                if ((int64_t)k == PT2[pi]) { uint64_t mis = 0, one = 0; for (int w = 0; w < W; w++) { mis += __builtin_popcountll(psnap[(size_t)pi * W + w] ^ Q[(size_t)PQ2[pi] * W + w]); one += __builtin_popcountll(psnap[(size_t)pi * W + w]); }
                    pthread_mutex_lock(&MU); PMIS[pi] += mis; PONE[pi] += one; pthread_mutex_unlock(&MU); } }
            if (WP && k > 0) { uint8_t pop = OPS[k - 1]; if (pop != 0x81) { int nq = (pop & 0x30) >> 4; uint32_t ws[3]; int n = 0;
                    if (nq == 3) { for (int j = 0; j < 3; j++) ws[n++] = Q3[j][pi3] & IDM; pi3++; } else if (nq == 2) { for (int j = 0; j < 2; j++) ws[n++] = Q2[j][pi2] & IDM; pi2++; } else if (nq == 1) { ws[n++] = Q1[pi1] & IDM; pi1++; }
                    for (int j = 0; j < n; j++) { uint32_t q = ws[j]; uint64_t a = 0; for (int w = 0; w < W; w++) a |= Q[(size_t)q * W + w]; int z = a != 0; live += z - nzf[q]; nzf[q] = z; } }
                WP[k - 1] = live; }
            if (LC) { static long si = 0; while (si < NLC && LC[si][1] == (int64_t)k) { memcpy(LSNAP + (size_t)si * W, Q + (size_t)LC[si][0] * W, W * 8); si++; }
                if ((int64_t)k >= LGMIN && ((int64_t)k - LGMIN) % LG == 0) lc_test(k, Q); }
            if (CKO) { static size_t ci = 0; while (ci < NCK && CK[ci] < (int64_t)k) ci++; if (ci < NCK && CK[ci] == (int64_t)k) { analyze(k, depth, Q); ci++; } }
            uint8_t op = OPS[k];
            const uint64_t *m = cur;
            uint8_t base;
            if (op == 0x81) {  // PUSH
                uint32_t c = CD[ic++] & IDM; const uint64_t *cb = B + (size_t)c * W;
                uint64_t *nx = stack + (size_t)(depth + 1) * W;
                for (int w = 0; w < W; w++) nx[w] = cur[w] & cb[w];
                depth++; cur = nx; if (depth >= MAXD) { fprintf(stderr, "stack overflow\n"); exit(4); }
                continue;
            }
            base = op & 0x7F;
            if (op & 0x80) {
                uint32_t c = CD[ic++] & IDM; const uint64_t *cb = B + (size_t)c * W;
                for (int w = 0; w < W; w++) tmp[w] = cur[w] & cb[w];
                m = tmp;
            }
            switch (base) {
            case 0x00: for (int w = 0; w < W; w++) P[w] ^= m[w]; break;               // NEG
            case 0x01: depth--; cur = stack + (size_t)depth * W; break;                // POP
            case 0x06: case 0x07: break;
            case 0x10: { uint64_t *a = Q + (size_t)(Q1[i1++] & IDM) * W; for (int w = 0; w < W; w++) P[w] ^= a[w] & m[w]; } break;
            case 0x11: { uint64_t *a = Q + (size_t)(Q1[i1++] & IDM) * W; for (int w = 0; w < W; w++) a[w] ^= m[w]; } break;
            case 0x12: { uint64_t *a = Q + (size_t)(Q1[i1++] & IDM) * W; for (int w = 0; w < W; w++) a[w] &= ~m[w]; } break;
            case 0x13: fprintf(stderr, "Z_POW\n"); exit(5);
            case 0x20: { uint64_t *a = Q + (size_t)(Q2[0][i2] & IDM) * W, *b = Q + (size_t)(Q2[1][i2] & IDM) * W; i2++;
                for (int w = 0; w < W; w++) P[w] ^= a[w] & b[w] & m[w]; } break;
            case 0x21: { uint64_t *a = Q + (size_t)(Q2[0][i2] & IDM) * W, *b = Q + (size_t)(Q2[1][i2] & IDM) * W; i2++;
                for (int w = 0; w < W; w++) b[w] ^= a[w] & m[w]; } break;
            case 0x22: { uint64_t *a = Q + (size_t)(Q2[0][i2] & IDM) * W, *b = Q + (size_t)(Q2[1][i2] & IDM) * W; i2++;
                for (int w = 0; w < W; w++) { uint64_t d = (a[w] ^ b[w]) & m[w]; a[w] ^= d; b[w] ^= d; } } break;
            case 0x30: case 0x31: case 0x32: {
                uint64_t *a = Q + (size_t)(Q3[0][i3] & IDM) * W, *b = Q + (size_t)(Q3[1][i3] & IDM) * W, *c = Q + (size_t)(Q3[2][i3] & IDM) * W; i3++;
                uint64_t ex = 0, fi_ = 0;
                if (base == 0x30) for (int w = 0; w < W; w++) { uint64_t f = a[w] & b[w] & c[w] & m[w]; P[w] ^= f; fi_ += __builtin_popcountll(a[w] & b[w] & m[w]); ex += __builtin_popcountll(m[w]); }
                else if (base == 0x31) for (int w = 0; w < W; w++) { uint64_t f = a[w] & b[w] & m[w]; c[w] ^= f; fi_ += __builtin_popcountll(f); ex += __builtin_popcountll(m[w]); }
                else for (int w = 0; w < W; w++) { uint64_t d = (b[w] ^ c[w]) & a[w] & m[w]; fi_ += __builtin_popcountll(d); b[w] ^= d; c[w] ^= d; ex += __builtin_popcountll(m[w]); }
                t->exec[ti] += ex; t->fire[ti] += fi_; ti++;
            } break;
            case 0x40: { uint64_t *bb = B + (size_t)(BT[ib++] & IDM) * W; for (int w = 0; w < W; w++) bb[w] &= ~m[w]; } break;
            case 0x41: { uint64_t *bb = B + (size_t)(BT[ib++] & IDM) * W; for (int w = 0; w < W; w++) bb[w] |= m[w]; } break;
            case 0x42: { uint64_t *bb = B + (size_t)(BT[ib++] & IDM) * W; for (int w = 0; w < W; w++) bb[w] ^= m[w]; } break;
            case 0x50: { uint64_t *a = Q + (size_t)(Q1[i1++] & IDM) * W; uint64_t *bb = B + (size_t)(BT[ib++] & IDM) * W;
                { uint64_t o1 = 0, ac = 0; for (int w = 0; w < W; w++) { o1 += __builtin_popcountll(a[w] & m[w]); ac += __builtin_popcountll(m[w]); } t->hone[hi] += o1; t->hact[hi] += ac; hi++; }
                static int samecl = -1; if (samecl < 0) samecl = getenv("WSIM_SAMECL") != 0; uint64_t rb = 0; if (samecl) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; rb = (rs >> 7 & 1) ? ~0ull : 0; }
                for (int w = 0; w < W; w++) { uint64_t r_; if (!samecl) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; r_ = rs; } else r_ = rb;
                    P[w] ^= r_ & a[w] & m[w]; bb[w] = (bb[w] & ~m[w]) | (r_ & m[w]); a[w] &= ~m[w]; } } break;
            default: fprintf(stderr, "unknown op %02x at %zu\n", op, k); exit(5);
            }
        }
        if (NPROBE) { if (pwrite(PRB_FD, pbuf, PB_WORDS * 8, (off_t)bt * PB_WORDS * 8) != (ssize_t)(PB_WORDS * 8)) { fprintf(stderr, "pwrite\n"); exit(6); } }
        if (STOP_AT >= 0) { pthread_mutex_lock(&MU); t->nshots += (uint64_t)W * 64; fprintf(stderr, "batch %d probed\n", bt); pthread_mutex_unlock(&MU); continue; }
        uint64_t lv = 0, lp = 0;
        for (int w = 0; w < W; w++) {
            uint64_t badv = 0, dz = 0;
            for (int i = 0; i < NIQ; i++) badv |= Q[(size_t)QIDS[i] * W + w] ^ qin[(size_t)i * W + w];
            for (uint32_t q = 0; q < NQ; q++) if (!isin[q]) dz |= Q[(size_t)q * W + w];
            uint64_t ve = badv | dz, pe = (P[w] ^ pexp[w]) & ~ve;
            lv += __builtin_popcountll(ve); lp += __builtin_popcountll(pe);
            for (int s = 0; s < 64; s++) {
                if ((ve >> s) & 1) fprintf(stderr, "FAIL batch %d shot %d value\n", bt, w * 64 + s);
                if ((pe >> s) & 1) fprintf(stderr, "FAIL batch %d shot %d phase\n", bt, w * 64 + s);
            }
        }
        pthread_mutex_lock(&MU);
        t->verr += lv; t->perr += lp; t->nshots += (uint64_t)W * 64;
        fprintf(stderr, "batch %d done (thread %d) verr %llu perr %llu\n", bt, t->tid, (unsigned long long)lv, (unsigned long long)lp);
        pthread_mutex_unlock(&MU);
    }
    fclose(fi); free(Q); free(B); free(P); free(buf); free(stack); free(tmp); free(isin);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: kmbsim c.kmb in.bin out.bin [threads] [seed]\n"); return 2; }
    NTHR = argc > 4 ? atoi(argv[4]) : 1; SEED = argc > 5 ? strtoull(argv[5], 0, 10) : 12345;
    if (getenv("KMBSIM_PAIRS")) { char *e = strdup(getenv("KMBSIM_PAIRS")); for (char *t = strtok(e, ","); t; t = strtok(0, ",")) { long long a1, a2; int q1, q2; if (sscanf(t, "%lld:%d:%lld:%d", &a1, &q1, &a2, &q2) == 4) { PT1[NPAIR] = a1; PQ1[NPAIR] = q1; PT2[NPAIR] = a2; PQ2[NPAIR] = q2; NPAIR++; } } }
    if (getenv("KMBSIM_STOP")) STOP_AT = strtoll(getenv("KMBSIM_STOP"), 0, 10);
    if (getenv("KMBSIM_ZCHK")) { char *e = strdup(getenv("KMBSIM_ZCHK")); ZCHK_OP = strtoll(strtok(e, ":"), 0, 10); char *t; while ((t = strtok(0, ","))) ZQ[NZQ++] = atoi(t); }
    if (getenv("KMBSIM_ZCOND")) ZCOND = strtoll(getenv("KMBSIM_ZCOND"), 0, 10);
    if (getenv("PSIM_PROBE")) { char *e = strdup(getenv("PSIM_PROBE")); char *sv1; for (char *t = strtok_r(e, ";", &sv1); t; t = strtok_r(0, ";", &sv1)) {
            char *sv2; char *a = strtok_r(t, ":", &sv2); PRB_OP[NPROBE] = strtoll(a, 0, 10); PRB_N[NPROBE] = 0;
            char *ql = strtok_r(0, ":", &sv2); char *sv3; for (char *q = strtok_r(ql, ",", &sv3); q; q = strtok_r(0, ",", &sv3)) PRB_Q[NPROBE][PRB_N[NPROBE]++] = atoi(q);
            NPROBE++; }
        PRB_FD = open(getenv("PSIM_PROBE_OUT") ? getenv("PSIM_PROBE_OUT") : "probe.bin", O_WRONLY | O_CREAT | O_TRUNC, 0644); }
    int fd = open(argv[1], O_RDONLY); struct stat st; fstat(fd, &st);
    const uint8_t *D = mmap(0, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    uint32_t hd[4]; memcpy(hd, D + 16, 16); NQ = hd[1]; NB = hd[2];
    size_t pos = 104;
    while (pos < (size_t)st.st_size) {
        uint64_t pt, pl; memcpy(&pt, D + pos, 8); memcpy(&pl, D + pos + 8, 8); pos += 16;
        const void *p = D + pos;
        switch (pt) {
        case 1: OPS = p; NOPS = pl; break;
        case 2: Q3[0] = p; break; case 3: Q3[1] = p; break; case 4: Q3[2] = p; break;
        case 5: Q2[0] = p; break; case 6: Q2[1] = p; break;
        case 7: Q1 = p; break; case 8: BT = p; break; case 9: CD = p; break;
        }
        pos += pl;
    }
    NTOFF = 0; for (size_t k = 0; k < NOPS; k++) if ((OPS[k] & 0x7C) == 0x30) NTOFF++;
    TOFF_OP = malloc(NTOFF * 8);
    { size_t j = 0; for (size_t k = 0; k < NOPS; k++) if ((OPS[k] & 0x7C) == 0x30) TOFF_OP[j++] = k; }
    for (size_t k = 0; k < NOPS; k++) if ((OPS[k] & 0x7F) == 0x50) NHMR++;
    HMR_OP = malloc(NHMR * 8 + 8); { size_t j = 0; for (size_t k = 0; k < NOPS; k++) if ((OPS[k] & 0x7F) == 0x50) HMR_OP[j++] = k; }
    fprintf(stderr, "ops %zu toffoli-like %zu NQ %u NB %u\n", NOPS, NTOFF, NQ, NB);
    INPATH = argv[2];
    FILE *fi = fopen(INPATH, "rb"); int32_t h[4]; if (fread(h, 4, 4, fi) != 4) return 3;
    NBATCH = h[0]; W = h[1]; NIQ = h[2]; NIB = h[3];
    QIDS = malloc(4 * NIQ); BIDS = malloc(4 * NIB);
    if (fread(QIDS, 4, NIQ, fi) != (size_t)NIQ || fread(BIDS, 4, NIB, fi) != (size_t)NIB) return 3;
    fclose(fi);
    for (int pr = 0; pr < NPROBE; pr++) PB_WORDS += (size_t)PRB_N[pr] * W;
    if (getenv("PSIM_GEN")) { const char *g = getenv("PSIM_GEN");
        FILE *fa = fopen("/home/sajid/Work/google_quantum_ai/work/dqi_prune/sim/antilog.bin", "rb"); if (fread(ALOG, 4, 4095, fa) != 4095) return 3; fclose(fa);
        for (int i = 0; i < 4095; i++) LOGT[ALOG[i]] = i;
        double wp[36]; FILE *fw = fopen("/home/sajid/Work/google_quantum_ai/work/dqi_prune/sim/wp.bin", "rb"); if (fread(wp, 8, 36, fw) != 36) return 3; fclose(fw);
        WPC[0] = 0; for (int i = 0; i < 36; i++) WPC[i + 1] = WPC[i] + wp[i];
        if (!strncmp(g, "k:", 2)) { GEN = 2; char *e = strdup(g + 2); for (char *t = strtok(e, ","); t; t = strtok(0, ",")) GEN_K[GEN_NK++] = atoi(t); } else GEN = 1;
        NBATCH = atoi(getenv("PSIM_NBATCH"));
        if (getenv("PSIM_META_OUT")) META_FD = open(getenv("PSIM_META_OUT"), O_WRONLY | O_CREAT | O_TRUNC, 0644); }
    if (getenv("LINCOV")) { FILE *f = fopen(getenv("LINCOV"), "rb"); fseek(f, 0, SEEK_END); NLC = ftell(f) / 32; fseek(f, 0, SEEK_SET); LC = malloc(NLC * 32); if (fread(LC, 32, NLC, f) != (size_t)NLC) return 3; fclose(f);
        if (getenv("LINCOV_G")) LG = atoll(getenv("LINCOV_G"));
        LSNAP = calloc((size_t)NLC * W, 8); LRES = calloc(NLC, 1); LGMIN = 0; LGN = NOPS / LG + 2;
        long *cnt = calloc(LGN + 1, sizeof(long));
        for (long i = 0; i < NLC; i++) for (int kd = 0; kd < 2; kd++) { int64_t t = kd ? LC[i][3] : LC[i][2]; int64_t g = (t / LG) * LG; if (g > LC[i][1]) cnt[g / LG]++; }
        LTOFF = calloc(LGN + 1, sizeof(long)); for (long g = 0; g < LGN; g++) LTOFF[g + 1] = LTOFF[g] + cnt[g]; NLT = LTOFF[LGN]; LTEST = malloc(NLT * sizeof(long));
        long *fill = calloc(LGN, sizeof(long));
        for (long i = 0; i < NLC; i++) for (int kd = 0; kd < 2; kd++) { int64_t t = kd ? LC[i][3] : LC[i][2]; int64_t g = (t / LG) * LG; if (g > LC[i][1]) { long gi = g / LG; LTEST[LTOFF[gi] + fill[gi]++] = (i << 1) | kd; } }
        fprintf(stderr, "lincov: %ld candidates, %ld tests\n", NLC, NLT); }
    if (getenv("WPROF_OUT")) { WP_PATH = getenv("WPROF_OUT"); WP = calloc(NOPS + 1, 2); }
    if (getenv("WSIM_CK")) { FILE *fc = fopen(getenv("WSIM_CK"), "rb"); fseek(fc, 0, SEEK_END); NCK = ftell(fc) / 8; fseek(fc, 0, SEEK_SET); CK = malloc(NCK * 8); if (fread(CK, 8, NCK, fc) != NCK) return 3; fclose(fc); CKO = fopen(getenv("WSIM_CK_OUT"), "w"); }
    if (getenv("PSIM_ZMAP")) { sscanf(getenv("PSIM_ZMAP"), "%lld:%lld:%lld", (long long *)&ZM_S, (long long *)&ZM_E, (long long *)&ZM_STEP);
        ZM_N = (ZM_E - ZM_S + ZM_STEP - 1) / ZM_STEP; ZM_ANY = calloc(ZM_N * NQ, 1); ZM_DEP = calloc(ZM_N, 1); }
    HDR_BYTES = 16 + 4L * NIQ + 4L * NIB; BATCH_WORDS = (size_t)(NIQ + NIB + 1) * W;
    Th *th = calloc(NTHR, sizeof(Th)); pthread_t *pt = malloc(NTHR * sizeof(pthread_t));
    for (int i = 0; i < NTHR; i++) { th[i].tid = i; th[i].exec = calloc(NTOFF, 8); th[i].fire = calloc(NTOFF, 8); th[i].hone = calloc(NHMR + 1, 8); th[i].hact = calloc(NHMR + 1, 8); pthread_create(&pt[i], 0, worker, &th[i]); }
    uint64_t verr = 0, perr = 0, ns = 0; double tot = 0;
    for (int i = 0; i < NTHR; i++) {
        pthread_join(pt[i], 0); verr += th[i].verr; perr += th[i].perr; ns += th[i].nshots;
        if (i) for (size_t j = 0; j < NTOFF; j++) { th[0].exec[j] += th[i].exec[j]; th[0].fire[j] += th[i].fire[j]; }
        if (i) for (size_t j = 0; j < NHMR; j++) { th[0].hone[j] += th[i].hone[j]; th[0].hact[j] += th[i].hact[j]; }
    }
    for (size_t j = 0; j < NTOFF; j++) tot += th[0].exec[j];
    FILE *fo = fopen(argv[3], "wb"); int64_t nt = NTOFF, n64 = ns;
    fwrite(&nt, 8, 1, fo); fwrite(th[0].exec, 8, NTOFF, fo); fwrite(th[0].fire, 8, NTOFF, fo); fwrite(TOFF_OP, 8, NTOFF, fo);
    fwrite(&n64, 8, 1, fo); fwrite(&verr, 8, 1, fo); fwrite(&perr, 8, 1, fo); fclose(fo);
    if (getenv("PSIM_HMR_OUT")) { FILE *fh = fopen(getenv("PSIM_HMR_OUT"), "wb"); int64_t n = NHMR; fwrite(&n, 8, 1, fh); fwrite(HMR_OP, 8, NHMR, fh); fwrite(th[0].hone, 8, NHMR, fh); fwrite(th[0].hact, 8, NHMR, fh); fclose(fh); }
    if (ZM_S >= 0) { FILE *fz = fopen(getenv("PSIM_ZMAP_OUT"), "wb"); int64_t h3[3] = {(int64_t)ZM_N, ZM_S, ZM_STEP}; fwrite(h3, 8, 3, fz); fwrite(ZM_DEP, 1, ZM_N, fz); fwrite(ZM_ANY, 1, ZM_N * NQ, fz); fclose(fz); }
    if (ZCHK_OP >= 0) printf("ZCHK op %lld: nonzero on %llu of %llu condition-active shots\n", (long long)ZCHK_OP, (unsigned long long)ZBAD, (unsigned long long)ZACT);
    for (int pi = 0; pi < NPAIR; pi++) printf("PAIR %lld:q%d vs %lld:q%d mismatches %llu (v=1 on %llu)\n", (long long)PT1[pi], PQ1[pi], (long long)PT2[pi], PQ2[pi], (unsigned long long)PMIS[pi], (unsigned long long)PONE[pi]);
    if (CKO) fclose(CKO);
    if (LC) { FILE *f = fopen(getenv("LINCOV_OUT"), "wb"); fwrite(LRES, 1, NLC, f); fclose(f); }
    if (WP) { FILE *f = fopen(WP_PATH, "wb"); fwrite(WP, 2, NOPS, f); fclose(f); }
    printf("shots %llu value_err %llu phase_err %llu mean_toffoli %.4f\n", (unsigned long long)ns, (unsigned long long)verr,
           (unsigned long long)perr, tot / (double)ns);
    return 0;
}
