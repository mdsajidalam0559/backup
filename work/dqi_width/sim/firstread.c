// firstread C.kmb A W1,W2,... : for each wire, from op A on: first touch, first op where it is read (control / CX source /
// SWAP / HMR / CSWAP), counts of CX-into and Z/CZ phase ops before that read.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#define IDM 0x1FFFFFFFu
int main(int argc, char **argv) {
    int fd = open(argv[1], O_RDONLY); struct stat st; fstat(fd, &st);
    const uint8_t *D = mmap(0, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    const uint8_t *OPS = 0; size_t NOPS = 0; const uint32_t *Q3[3], *Q2[2], *Q1;
    size_t pos = 104;
    while (pos < (size_t)st.st_size) { uint64_t pt, pl; memcpy(&pt, D + pos, 8); memcpy(&pl, D + pos + 8, 8); pos += 16; const void *p = D + pos;
        switch (pt) { case 1: OPS = p; NOPS = pl; break; case 2: Q3[0] = p; break; case 3: Q3[1] = p; break; case 4: Q3[2] = p; break; case 5: Q2[0] = p; break; case 6: Q2[1] = p; break; case 7: Q1 = p; break; }
        pos += pl; }
    int64_t A = atoll(argv[2]); int want[1024] = {0}; int wl[1024], nw = 0; { char *e = strdup(argv[3]); for (char *t = strtok(e, ","); t; t = strtok(0, ",")) { wl[nw] = atoi(t); want[wl[nw]] = nw + 1; nw++; } }
    int64_t ft[1024], fr[1024]; int ncx[1024] = {0}, nph[1024] = {0}, nccx[1024] = {0}; uint8_t frop[1024]; for (int i = 0; i < nw; i++) ft[i] = fr[i] = -1;
    size_t i3 = 0, i2 = 0, i1 = 0;
    for (size_t k = 0; k < NOPS; k++) {
        uint8_t op = OPS[k]; if (op == 0x81) continue; uint8_t base = op & 0x7F; int nq = (op & 0x30) >> 4; uint32_t w[3]; int n = 0;
        if (nq == 3) { for (int j = 0; j < 3; j++) w[n++] = Q3[j][i3] & IDM; i3++; } else if (nq == 2) { for (int j = 0; j < 2; j++) w[n++] = Q2[j][i2] & IDM; i2++; } else if (nq == 1) { w[n++] = Q1[i1] & IDM; i1++; }
        if ((int64_t)k < A) continue;
        for (int j = 0; j < n; j++) { int id = want[w[j]]; if (!id) continue; id--; if (fr[id] >= 0) continue;
            if (ft[id] < 0) ft[id] = k;
            int isread = 1;
            if (base == 0x21 && j == 1) { ncx[id]++; isread = 0; }
            else if (base == 0x31 && j == 2) { nccx[id]++; isread = 0; }
            else if (base == 0x10 || base == 0x20 || base == 0x30) { nph[id]++; isread = 0; }
            else if (base == 0x11) isread = 0;
            if (isread) { fr[id] = k; frop[id] = op; } }
    }
    for (int i = 0; i < nw; i++) printf("q%d first_touch %lld first_read %lld op %02x cx_into %d ccx_into %d phase_ops %d\n", wl[i], (long long)ft[i], (long long)fr[i], frop[i], ncx[i], nccx[i], nph[i]);
    return 0;
}
