// taint: which Toffolis are conditioned (directly or via derived classical bits) only on outcomes of
// "matched" HMRs (ops listed in MATCH file).  Usage: kmbtaint C.kmb MATCH.tsv EXEC.out OUT.tsv
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#define IDM 0x1FFFFFFFu
#define NWD 13  // 12*64=768 matched + bit 767.. use word 12 bit 0 as OTHER
typedef struct { uint64_t w[NWD]; } T;
static inline void tor(T *a, const T *b) { for (int i = 0; i < NWD; i++) a->w[i] |= b->w[i]; }
int main(int argc, char **argv) {
    int fd = open(argv[1], O_RDONLY); struct stat st; fstat(fd, &st);
    const uint8_t *D = mmap(0, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    uint32_t hd[4]; memcpy(hd, D + 16, 16); uint32_t NB = hd[2];
    const uint8_t *OPS = 0; size_t NOPS = 0; const uint32_t *Q1 = 0, *BT = 0, *CD = 0;
    size_t pos = 104;
    while (pos < (size_t)st.st_size) { uint64_t pt, pl; memcpy(&pt, D + pos, 8); memcpy(&pl, D + pos + 8, 8); pos += 16;
        const uint32_t *p = (const uint32_t *)(D + pos);
        switch (pt) { case 1: OPS = D + pos; NOPS = pl; break; case 7: Q1 = p; break; case 8: BT = p; break; case 9: CD = p; break; } pos += pl; }
    // matched HMR ops
    int *mid = calloc(NOPS, sizeof(int)); FILE *fm = fopen(argv[2], "r"); unsigned long long h, t; unsigned q1, q2; char line[256]; int nm = 0;
    while (fgets(line, sizeof line, fm)) { if (sscanf(line, "%llu %u %llu %u", &h, &q1, &t, &q2) == 4) { if (!mid[h]) mid[h] = ++nm; } }
    fprintf(stderr, "matched %d\n", nm);
    FILE *fe = fopen(argv[3], "rb"); int64_t nt; fread(&nt, 8, 1, fe); uint64_t *ex = malloc(nt * 8); fread(ex, 8, nt, fe);
    uint64_t *fi = malloc(nt * 8); fread(fi, 8, nt, fe); int64_t *top = malloc(nt * 8); fread(top, 8, nt, fe); int64_t ns; fread(&ns, 8, 1, fe);
    T *bt = calloc(NB, sizeof(T)); T stk[600]; int d = 0; memset(&stk[0], 0, sizeof(T));
    size_t i1 = 0, ib = 0, ic = 0, ti = 0; int nq;
    FILE *fo = fopen(argv[4], "w"); double tot = 0;
    for (size_t k = 0; k < NOPS; k++) {
        uint8_t o = OPS[k], b = o & 0x7F; nq = (o & 0x30) >> 4;
        if (o == 0x81) { uint32_t c = CD[ic++] & IDM; stk[d + 1] = stk[d]; tor(&stk[d + 1], &bt[c]); d++; continue; }
        T cur = stk[d];
        if (o & 0x80) { uint32_t c = CD[ic++] & IDM; tor(&cur, &bt[c]); }
        int condd = (o & 0x80) || d > 0;
        if (b == 0x01) { d--; continue; }
        if (nq == 1) { uint32_t q = Q1[i1++]; (void)q; }
        if (b == 0x40 || b == 0x41) { uint32_t x = BT[ib++] & IDM; if (!condd) memset(&bt[x], 0, sizeof(T)); else tor(&bt[x], &cur); }
        else if (b == 0x42) { uint32_t x = BT[ib++] & IDM; tor(&bt[x], &cur); }
        else if (b == 0x50) { uint32_t x = BT[ib++] & IDM; T nt2; memset(&nt2, 0, sizeof nt2);
            if (mid[k] && !condd) { int j = mid[k] - 1; nt2.w[j / 64] |= 1ull << (j % 64); } else nt2.w[12] |= 1;
            if (condd) { tor(&nt2, &cur); tor(&nt2, &bt[x]); } bt[x] = nt2; }
        if (b == 0x30 || b == 0x31 || b == 0x32) {
            int any = 0, other = cur.w[12] & 1; for (int i = 0; i < 12; i++) any |= cur.w[i] != 0;
            if (any && !other) { double p = (double)ex[ti] / ns; tot += p; fprintf(fo, "%zu\t%zu\t%.5f", ti, k, p);
                for (int i = 0; i < 12; i++) for (int j = 0; j < 64; j++) if (cur.w[i] >> j & 1) fprintf(fo, "\t%d", i * 64 + j + 1); fprintf(fo, "\n"); }
            ti++;
        }
    }
    printf("toffolis conditioned only on matched-HMR outcomes: exec/shot %.3f\n", tot);
    return 0;
}
