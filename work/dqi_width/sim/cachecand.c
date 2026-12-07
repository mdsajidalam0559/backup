// cachecand C.kmb SEGS : for each idle segment (w s e f l), report the op at s-1 (last touch before the idle stretch):
// type, operands, condition flag/depth. Output: w s e f l opname a b c cond depth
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
    FILE *fs = fopen(argv[2], "r"); long n = 0; int64_t (*sg)[5] = malloc(sizeof(int64_t[5]) * 600000);
    while (fscanf(fs, "%lld %lld %lld %lld %lld", (long long *)&sg[n][0], (long long *)&sg[n][1], (long long *)&sg[n][2], (long long *)&sg[n][3], (long long *)&sg[n][4]) == 5) n++;
    // map op index -> needed: sort queries by s-1
    long *ord = malloc(n * sizeof(long)); for (long i = 0; i < n; i++) ord[i] = i;
    int cmp(const void *x, const void *y) { int64_t a = sg[*(long *)x][1], b = sg[*(long *)y][1]; return a < b ? -1 : a > b; }
    qsort(ord, n, sizeof(long), cmp);
    size_t i3 = 0, i2 = 0, i1 = 0; int depth = 0; long qi = 0;
    for (size_t k = 0; k < NOPS && qi < n; k++) {
        uint8_t op = OPS[k]; uint32_t a = 0, b = 0, c = 0; int nq = (op & 0x30) >> 4;
        if (op == 0x81) { depth++; } else if ((op & 0x7F) == 0x01) depth--;
        else { if (nq == 3) { a = Q3[0][i3] & IDM; b = Q3[1][i3] & IDM; c = Q3[2][i3] & IDM; i3++; } else if (nq == 2) { a = Q2[0][i2] & IDM; b = Q2[1][i2] & IDM; i2++; } else if (nq == 1) { a = Q1[i1] & IDM; i1++; } }
        while (qi < n && sg[ord[qi]][1] - 1 == (int64_t)k) { long i = ord[qi++];
            printf("%lld %lld %lld %lld %lld %02x %u %u %u %d %d\n", (long long)sg[i][0], (long long)sg[i][1], (long long)sg[i][2], (long long)sg[i][3], (long long)sg[i][4], op, a, b, c, (op & 0x80) ? 1 : 0, depth); }
        while (qi < n && sg[ord[qi]][1] - 1 < (int64_t)k) qi++;
    }
    return 0;
}
