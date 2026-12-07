// per-HMR fix-up cost: executed Toffolis whose condition set (own + PUSH stack) contains a bit last written by that
// HMR (direct only). Usage: hmrcost C.kmb EXEC.out > out.tsv  (hmr_op, qubit, cost/shot, n_toffoli, n_condbits_total)
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#define IDM 0x1FFFFFFFu
int main(int argc, char **argv) {
    int fd = open(argv[1], O_RDONLY); struct stat st; fstat(fd, &st);
    const uint8_t *D = mmap(0, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    uint32_t hd[4]; memcpy(hd, D + 16, 16); uint32_t NB = hd[2];
    const uint8_t *OPS = 0; size_t NOPS = 0; const uint32_t *Q1 = 0, *BT = 0, *CD = 0; size_t pos = 104;
    while (pos < (size_t)st.st_size) { uint64_t pt, pl; memcpy(&pt, D + pos, 8); memcpy(&pl, D + pos + 8, 8); pos += 16;
        const uint32_t *p = (const uint32_t *)(D + pos);
        switch (pt) { case 1: OPS = D + pos; NOPS = pl; break; case 7: Q1 = p; break; case 8: BT = p; break; case 9: CD = p; break; } pos += pl; }
    FILE *fe = fopen(argv[2], "rb"); int64_t nt; if (fread(&nt, 8, 1, fe) != 1) return 3; uint64_t *ex = malloc(nt * 8); if (fread(ex, 8, nt, fe) != (size_t)nt) return 3;
    fseek(fe, 8 + 8 * nt * 3, SEEK_SET); int64_t ns; if (fread(&ns, 8, 1, fe) != 1) return 3;
    int64_t *wr = malloc(NB * 8); for (uint32_t b = 0; b < NB; b++) wr[b] = -1;
    uint32_t *hq = calloc(NOPS / 1 + 1, 0 ? 1 : 0); (void)hq;
    double *cost = calloc(NOPS, sizeof(double)); uint32_t *hqq = calloc(NOPS, 4); int *nto = calloc(NOPS, sizeof(int));
    uint32_t stk[1024]; int d = 0; size_t i1 = 0, ib = 0, ic = 0, ti = 0;
    for (size_t k = 0; k < NOPS; k++) {
        uint8_t o = OPS[k], b = o & 0x7F, nq = (o & 0x30) >> 4;
        if (o == 0x81) { stk[d++] = CD[ic++] & IDM; continue; }
        if (b == 0x01) { d--; continue; }
        int32_t own = -1; if (o & 0x80) own = CD[ic++] & IDM;
        uint32_t q = 0; if (nq == 1) q = Q1[i1++] & IDM;
        if ((b >= 0x40 && b <= 0x42) || b == 0x50) { uint32_t bb = BT[ib++] & IDM; if (b == 0x50 && d == 0 && own < 0) { wr[bb] = k; hqq[k] = q; } else wr[bb] = -1; }
        if ((o & 0x7C) == 0x30) {
            double pe = (double)ex[ti] / ns; ti++;
            int64_t seen[1100]; int ns_ = 0;
            for (int j = 0; j <= d; j++) { uint32_t cb = j < d ? stk[j] : (uint32_t)own; if (j == d && own < 0) break; int64_t w = wr[cb]; if (w < 0) continue;
                int dup = 0; for (int x = 0; x < ns_; x++) if (seen[x] == w) dup = 1; if (!dup && ns_ < 1100) { seen[ns_++] = w; cost[w] += pe; nto[w]++; } }
        }
    }
    for (size_t k = 0; k < NOPS; k++) if (cost[k] > 0.01) printf("%zu\t%u\t%.3f\t%d\n", k, hqq[k], cost[k], nto[k]);
    return 0;
}
