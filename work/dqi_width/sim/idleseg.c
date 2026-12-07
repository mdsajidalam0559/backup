// idleseg C.kmb PEAKS.bin(int64 pairs a,b) : idle segments (wire untouched on ops s..e-1) that contain >=1 whole peak range.
// Output text: w s e first_range last_range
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
    uint32_t hd[4]; memcpy(hd, D + 16, 16); uint32_t NQ = hd[1];
    const uint8_t *OPS = 0; size_t NOPS = 0; const uint32_t *Q3[3], *Q2[2], *Q1;
    size_t pos = 104;
    while (pos < (size_t)st.st_size) { uint64_t pt, pl; memcpy(&pt, D + pos, 8); memcpy(&pl, D + pos + 8, 8); pos += 16; const void *p = D + pos;
        switch (pt) { case 1: OPS = p; NOPS = pl; break; case 2: Q3[0] = p; break; case 3: Q3[1] = p; break; case 4: Q3[2] = p; break; case 5: Q2[0] = p; break; case 6: Q2[1] = p; break; case 7: Q1 = p; break; }
        pos += pl; }
    FILE *fp = fopen(argv[2], "rb"); fseek(fp, 0, SEEK_END); long np = ftell(fp) / 16; fseek(fp, 0, SEEK_SET);
    int64_t *P = malloc(np * 16); if (fread(P, 16, np, fp) != (size_t)np) return 3;
    int64_t *last = malloc(NQ * 8), *rf = malloc(NQ * 8), *rl = malloc(NQ * 8);
    for (uint32_t q = 0; q < NQ; q++) { last[q] = -1; rf[q] = -1; }
    size_t i3 = 0, i2 = 0, i1 = 0; long ri = 0;
    for (size_t k = 0; k <= NOPS; k++) {
        while (ri < np && P[2 * ri + 1] == (int64_t)k) {  // range ri ends before op k
            for (uint32_t q = 0; q < NQ; q++) if (last[q] < P[2 * ri]) { if (rf[q] < 0) rf[q] = ri; rl[q] = ri; }
            ri++; }
        if (k == NOPS) break;
        uint8_t op = OPS[k]; if (op == 0x81) continue; int nq = (op & 0x30) >> 4; uint32_t w[3]; int n = 0;
        if (nq == 3) { for (int j = 0; j < 3; j++) w[n++] = Q3[j][i3] & IDM; i3++; } else if (nq == 2) { for (int j = 0; j < 2; j++) w[n++] = Q2[j][i2] & IDM; i2++; } else if (nq == 1) { w[n++] = Q1[i1] & IDM; i1++; }
        for (int j = 0; j < n; j++) { uint32_t q = w[j];
            if (rf[q] >= 0) { printf("%u %lld %zu %lld %lld\n", q, (long long)(last[q] + 1), k, (long long)rf[q], (long long)rl[q]); rf[q] = -1; }
            last[q] = k; }
    }
    for (uint32_t q = 0; q < NQ; q++) if (rf[q] >= 0) printf("%u %lld %zu %lld %lld\n", q, (long long)(last[q] + 1), NOPS, (long long)rf[q], (long long)rl[q]);
    return 0;
}
