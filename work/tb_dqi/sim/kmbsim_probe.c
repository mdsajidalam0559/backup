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
static size_t PROBE_EVERY = 0; static uint16_t *PROBE_CNT = 0;
static int NPAIR = 0; static int64_t PT1[16], PT2[16]; static int PQ1[16], PQ2[16]; static uint64_t PMIS[16], PONE[16];
static int64_t ZCHK_OP = -1; static int ZQ[64], NZQ = 0; static uint64_t ZBAD = 0, ZACT = 0; static int64_t ZCOND = -1;  // optional: stop after this many ops (prefix sim)

typedef struct { int tid; uint64_t *exec, *fire; uint64_t verr, perr, nshots; } Th;
static pthread_mutex_t MU = PTHREAD_MUTEX_INITIALIZER;

static void *worker(void *arg) {
    Th *t = arg;
    FILE *fi = fopen(INPATH, "rb");
    uint64_t *Q = malloc((size_t)NQ * W * 8), *B = malloc((size_t)NB * W * 8), *P = malloc(W * 8);
    uint64_t *buf = malloc(BATCH_WORDS * 8);
    char *isin = calloc(NQ, 1); for (int i = 0; i < NIQ; i++) isin[QIDS[i]] = 1;
    enum { MAXD = 512 };
    uint64_t *stack = malloc((size_t)(MAXD + 1) * W * 8), *tmp = malloc(W * 8), *psnap = malloc((size_t)16 * W * 8);
    uint64_t rs = (SEED + 0x1234567ull * (t->tid + 1)) * 0x9E3779B97F4A7C15ull + 1;
    for (int bt = t->tid; bt < (PROBE_EVERY ? 1 : NBATCH); bt += NTHR) {
        fseek(fi, HDR_BYTES + (long)bt * BATCH_WORDS * 8, SEEK_SET);
        if (fread(buf, 8, BATCH_WORDS, fi) != BATCH_WORDS) { fprintf(stderr, "short read\n"); exit(3); }
        const uint64_t *qin = buf, *bin = buf + (size_t)NIQ * W, *pexp = buf + (size_t)(NIQ + NIB) * W;
        memset(Q, 0, (size_t)NQ * W * 8); memset(B, 0, (size_t)NB * W * 8); memset(P, 0, W * 8);
        for (int i = 0; i < NIQ; i++) memcpy(Q + (size_t)QIDS[i] * W, qin + (size_t)i * W, W * 8);
        for (int i = 0; i < NIB; i++) memcpy(B + (size_t)BIDS[i] * W, bin + (size_t)i * W, W * 8);
        int depth = 0; uint64_t *cur = stack; for (int w = 0; w < W; w++) cur[w] = ~0ull;
        size_t i3 = 0, i2 = 0, i1 = 0, ib = 0, ic = 0, ti = 0;
        size_t nops = STOP_AT >= 0 ? (size_t)STOP_AT : NOPS;
        for (size_t k = 0; k < nops; k++) {
            if ((int64_t)k == ZCHK_OP) { uint64_t bad = 0, act = 0; for (int w = 0; w < W; w++) { uint64_t any = 0; for (int i = 0; i < NZQ; i++) any |= Q[(size_t)ZQ[i] * W + w];
                    uint64_t cm = ZCOND >= 0 ? B[(size_t)ZCOND * W + w] : ~0ull; bad += __builtin_popcountll(any & cm); act += __builtin_popcountll(cm); }
                pthread_mutex_lock(&MU); ZBAD += bad; ZACT += act; pthread_mutex_unlock(&MU); }
            if (PROBE_EVERY && k % PROBE_EVERY == 0) { int z = 0; for (uint32_t q = 0; q < NQ; q++) { uint64_t acc = 0; const uint64_t *qq = Q + (size_t)q * W; for (int w = 0; w < W; w++) acc |= qq[w]; z += !acc; } PROBE_CNT[k / PROBE_EVERY] = z; }
            for (int pi = 0; pi < NPAIR; pi++) {
                if ((int64_t)k == PT1[pi]) memcpy(psnap + (size_t)pi * W, Q + (size_t)PQ1[pi] * W, W * 8);
                if ((int64_t)k == PT2[pi]) { uint64_t mis = 0, one = 0; for (int w = 0; w < W; w++) { mis += __builtin_popcountll(psnap[(size_t)pi * W + w] ^ Q[(size_t)PQ2[pi] * W + w]); one += __builtin_popcountll(psnap[(size_t)pi * W + w]); }
                    pthread_mutex_lock(&MU); PMIS[pi] += mis; PONE[pi] += one; pthread_mutex_unlock(&MU); } }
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
                for (int w = 0; w < W; w++) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17;
                    P[w] ^= rs & a[w] & m[w]; bb[w] = (bb[w] & ~m[w]) | (rs & m[w]); a[w] &= ~m[w]; } } break;
            default: fprintf(stderr, "unknown op %02x at %zu\n", op, k); exit(5);
            }
        }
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
    if (getenv("KMBSIM_PROBE")) { PROBE_EVERY = strtoull(getenv("KMBSIM_PROBE"), 0, 10); PROBE_CNT = calloc(200000000 / PROBE_EVERY + 2, 2); }
    if (getenv("KMBSIM_PAIRS")) { char *e = strdup(getenv("KMBSIM_PAIRS")); for (char *t = strtok(e, ","); t; t = strtok(0, ",")) { long long a1, a2; int q1, q2; if (sscanf(t, "%lld:%d:%lld:%d", &a1, &q1, &a2, &q2) == 4) { PT1[NPAIR] = a1; PQ1[NPAIR] = q1; PT2[NPAIR] = a2; PQ2[NPAIR] = q2; NPAIR++; } } }
    if (getenv("KMBSIM_STOP")) STOP_AT = strtoll(getenv("KMBSIM_STOP"), 0, 10);
    if (getenv("KMBSIM_ZCHK")) { char *e = strdup(getenv("KMBSIM_ZCHK")); ZCHK_OP = strtoll(strtok(e, ":"), 0, 10); char *t; while ((t = strtok(0, ","))) ZQ[NZQ++] = atoi(t); }
    if (getenv("KMBSIM_ZCOND")) ZCOND = strtoll(getenv("KMBSIM_ZCOND"), 0, 10);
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
    fprintf(stderr, "ops %zu toffoli-like %zu NQ %u NB %u\n", NOPS, NTOFF, NQ, NB);
    INPATH = argv[2];
    FILE *fi = fopen(INPATH, "rb"); int32_t h[4]; if (fread(h, 4, 4, fi) != 4) return 3;
    NBATCH = h[0]; W = h[1]; NIQ = h[2]; NIB = h[3];
    QIDS = malloc(4 * NIQ); BIDS = malloc(4 * NIB);
    if (fread(QIDS, 4, NIQ, fi) != (size_t)NIQ || fread(BIDS, 4, NIB, fi) != (size_t)NIB) return 3;
    fclose(fi);
    HDR_BYTES = 16 + 4L * NIQ + 4L * NIB; BATCH_WORDS = (size_t)(NIQ + NIB + 1) * W;
    Th *th = calloc(NTHR, sizeof(Th)); pthread_t *pt = malloc(NTHR * sizeof(pthread_t));
    for (int i = 0; i < NTHR; i++) { th[i].tid = i; th[i].exec = calloc(NTOFF, 8); th[i].fire = calloc(NTOFF, 8); pthread_create(&pt[i], 0, worker, &th[i]); }
    uint64_t verr = 0, perr = 0, ns = 0; double tot = 0;
    for (int i = 0; i < NTHR; i++) {
        pthread_join(pt[i], 0); verr += th[i].verr; perr += th[i].perr; ns += th[i].nshots;
        if (i) for (size_t j = 0; j < NTOFF; j++) { th[0].exec[j] += th[i].exec[j]; th[0].fire[j] += th[i].fire[j]; }
    }
    for (size_t j = 0; j < NTOFF; j++) tot += th[0].exec[j];
    FILE *fo = fopen(argv[3], "wb"); int64_t nt = NTOFF, n64 = ns;
    fwrite(&nt, 8, 1, fo); fwrite(th[0].exec, 8, NTOFF, fo); fwrite(th[0].fire, 8, NTOFF, fo); fwrite(TOFF_OP, 8, NTOFF, fo);
    fwrite(&n64, 8, 1, fo); fwrite(&verr, 8, 1, fo); fwrite(&perr, 8, 1, fo); fclose(fo);
    if (ZCHK_OP >= 0) printf("ZCHK op %lld: nonzero on %llu of %llu condition-active shots\n", (long long)ZCHK_OP, (unsigned long long)ZBAD, (unsigned long long)ZACT);
    if (PROBE_EVERY) { FILE *pf = fopen("probe_zero.bin", "wb"); fwrite(PROBE_CNT, 2, NOPS / PROBE_EVERY + 1, pf); fclose(pf); }
    for (int pi = 0; pi < NPAIR; pi++) printf("PAIR %lld:q%d vs %lld:q%d mismatches %llu (v=1 on %llu)\n", (long long)PT1[pi], PQ1[pi], (long long)PT2[pi], PQ2[pi], (unsigned long long)PMIS[pi], (unsigned long long)PONE[pi]);
    printf("shots %llu value_err %llu phase_err %llu mean_toffoli %.4f\n", (unsigned long long)ns, (unsigned long long)verr,
           (unsigned long long)perr, tot / (double)ns);
    return 0;
}
