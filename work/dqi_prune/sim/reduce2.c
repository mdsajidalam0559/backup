// reduce2 RED.kmb OUT.kmb: backward classical-bit liveness on a reduce.py output (no CX-class ops left).
// Keeps Toffoli/HMR/R always; bit ops only if their target bit is live; PUSH/POP blocks only if they contain a kept op.
// Screening only (validated against the full circuit's executed-Toffoli counts).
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
    const uint8_t *OPS = 0; size_t NOPS = 0; const uint32_t *Q3[3] = {0}, *Q1 = 0, *BT = 0, *CD = 0; size_t pos = 104;
    size_t regstart = 104, regend = 104; int seenreg = 0;
    while (pos < (size_t)st.st_size) { uint64_t pt, pl; memcpy(&pt, D + pos, 8); memcpy(&pl, D + pos + 8, 8);
        if (pt == 0) { if (!seenreg) regstart = pos; seenreg = 1; regend = pos + 16 + pl; }
        pos += 16; const uint32_t *p = (const uint32_t *)(D + pos);
        switch (pt) { case 1: OPS = D + pos; NOPS = pl; break; case 2: Q3[0] = p; break; case 3: Q3[1] = p; break; case 4: Q3[2] = p; break;
            case 7: Q1 = p; break; case 8: BT = p; break; case 9: CD = p; break; } pos += pl; }
    size_t n3 = 0, n1 = 0, nb = 0, nc = 0;
    for (size_t k = 0; k < NOPS; k++) { uint8_t o = OPS[k], b = o & 0x7F, nq = (o & 0x30) >> 4;
        if (o == 0x81) { nc++; continue; } if (nq == 3) n3++; else if (nq == 1) n1++;
        if ((b >= 0x40 && b <= 0x42) || b == 0x50) nb++; if (o & 0x80) nc++; }
    uint8_t *keep = calloc(NOPS, 1), *live = calloc(NB, 1);
    int64_t *popi = malloc(sizeof(int64_t) * 4096); uint8_t *need = malloc(4096); int sp = 0;
    size_t i3 = n3, i1 = n1, ib = nb, ic = nc;
    for (int64_t k = (int64_t)NOPS - 1; k >= 0; k--) {
        uint8_t o = OPS[k], b = o & 0x7F, nq = (o & 0x30) >> 4;
        if (o == 0x81) { ic--; sp--; if (need[sp]) { keep[k] = 1; keep[popi[sp]] = 1; live[CD[ic] & IDM] = 1; if (sp) need[sp - 1] = 1; } continue; }
        if (b == 0x01) { popi[sp] = k; need[sp] = 0; sp++; continue; }
        if (nq == 3) i3--; else if (nq == 1) i1--;
        int64_t cond = -1; if (o & 0x80) { ic--; cond = CD[ic] & IDM; }
        int isbit = (b >= 0x40 && b <= 0x42) || b == 0x50; uint32_t t = 0; if (isbit) { ib--; t = BT[ib] & IDM; }
        int nd = ((o & 0x7C) == 0x30) || b == 0x50 || b == 0x12;
        if (b >= 0x40 && b <= 0x42) { nd = live[t]; if (nd && b != 0x42 && cond < 0 && sp == 0) live[t] = 0; }
        else if (b == 0x50) { if (cond < 0 && sp == 0) live[t] = 0; }
        if (nd) { keep[k] = 1; if (cond >= 0) live[cond] = 1; if (sp) need[sp - 1] = 1; }
    }
    // write
    size_t K = 0, k3 = 0, k1 = 0, kb = 0, kc = 0;
    for (size_t k = 0; k < NOPS; k++) if (keep[k]) { uint8_t o = OPS[k], b = o & 0x7F, nq = (o & 0x30) >> 4; K++;
        if (o == 0x81) { kc++; continue; } if (nq == 3) k3++; else if (nq == 1) k1++; if ((b >= 0x40 && b <= 0x42) || b == 0x50) kb++; if (o & 0x80) kc++; }
    uint8_t *ops = malloc(K); uint32_t *a3[3] = {malloc(4 * k3 + 4), malloc(4 * k3 + 4), malloc(4 * k3 + 4)}, *a1 = malloc(4 * k1 + 4), *ab = malloc(4 * kb + 4), *ac = malloc(4 * kc + 4);
    size_t j = 0, j3 = 0, j1 = 0, jb = 0, jc = 0; i3 = i1 = ib = ic = 0;
    for (size_t k = 0; k < NOPS; k++) { uint8_t o = OPS[k], b = o & 0x7F, nq = (o & 0x30) >> 4; int kp = keep[k];
        if (kp) ops[j++] = o;
        if (o == 0x81) { if (kp) ac[jc++] = CD[ic]; ic++; continue; }
        if (nq == 3) { if (kp) { for (int x = 0; x < 3; x++) a3[x][j3] = Q3[x][i3]; j3++; } i3++; }
        else if (nq == 1) { if (kp) a1[j1++] = Q1[i1]; i1++; }
        if ((b >= 0x40 && b <= 0x42) || b == 0x50) { if (kp) ab[jb++] = BT[ib]; ib++; }
        if (o & 0x80) { if (kp) ac[jc++] = CD[ic]; ic++; } }
    FILE *f = fopen(argv[2], "wb"); fwrite(D, 1, 32, f);
    uint64_t cnt[9] = {K, k3, 0, k1, kb, kc, 0, 0, 0}; fwrite(cnt, 8, 9, f);
    fwrite(D + regstart, 1, regend - regstart, f);
    #define PK(t, ptr, bytes) { uint64_t h2[2] = {t, (uint64_t)(bytes)}; fwrite(h2, 8, 2, f); if (bytes) fwrite(ptr, 1, bytes, f); }
    PK(1, ops, K); PK(2, a3[0], 4 * k3); PK(3, a3[1], 4 * k3); PK(4, a3[2], 4 * k3); PK(5, 0, 0); PK(6, 0, 0); PK(7, a1, 4 * k1); PK(8, ab, 4 * kb); PK(9, ac, 4 * kc);
    PK(10, 0, 0); { uint64_t z = 0; PK(11, &z, 8); }
    fclose(f); fprintf(stderr, "kept %zu of %zu (toffoli %zu)\n", K, NOPS, k3); return 0;
}
