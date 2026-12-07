// list depth-0 unconditioned HMR q b immediately followed by PUSH_CONDITION if b whose block has Toffolis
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
    const uint8_t *OPS = 0; size_t NOPS = 0; const uint32_t *Q1 = 0, *BT = 0, *CD = 0; size_t pos = 104;
    while (pos < (size_t)st.st_size) { uint64_t pt, pl; memcpy(&pt, D + pos, 8); memcpy(&pl, D + pos + 8, 8); pos += 16;
        const uint32_t *p = (const uint32_t *)(D + pos);
        switch (pt) { case 1: OPS = D + pos; NOPS = pl; break; case 7: Q1 = p; break; case 8: BT = p; break; case 9: CD = p; break; } pos += pl; }
    size_t i1 = 0, ib = 0, ic = 0; int d = 0;
    for (size_t k = 0; k < NOPS; k++) {
        uint8_t o = OPS[k], b = o & 0x7F, nq = (o & 0x30) >> 4;
        if (o == 0x81) { ic++; d++; continue; }
        if (b == 0x01) { d--; continue; }
        uint32_t q = 0, bit = 0;
        if (nq == 1) q = Q1[i1++] & IDM;
        if ((b >= 0x40 && b <= 0x42) || b == 0x50) bit = BT[ib++] & IDM;
        int own = o & 0x80; if (own) ic++;
        if (b == 0x50 && d == 0 && !own && k + 1 < NOPS && OPS[k + 1] == 0x81 && (CD[ic] & IDM) == bit) {
            int dd = 0, nt = 0; size_t e = k + 1;
            for (; e < NOPS; e++) { uint8_t oo = OPS[e]; if (oo == 0x81) dd++; else if ((oo & 0x7F) == 0x01) { if (--dd == 0) break; } else if ((oo & 0x7C) == 0x30) nt++; }
            if (nt) printf("%zu\t%u\t%u\t%zu\t%d\n", k, q, bit, e, nt);
        }
    }
    return 0;
}
