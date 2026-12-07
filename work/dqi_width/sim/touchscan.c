// touchscan C.kmb A B : per qubit, number of touches in ops [A,B), first and last touch op in range, last touch before A, first touch at/after B.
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
    int64_t A = atoll(argv[2]), B = atoll(argv[3]);
    int64_t *cnt = calloc(NQ, 8), *fst = malloc(NQ * 8), *lst = malloc(NQ * 8), *bef = malloc(NQ * 8), *aft = malloc(NQ * 8);
    for (uint32_t q = 0; q < NQ; q++) { fst[q] = lst[q] = bef[q] = aft[q] = -1; }
    size_t i3 = 0, i2 = 0, i1 = 0;
    for (size_t k = 0; k < NOPS; k++) {
        uint8_t op = OPS[k]; if (op == 0x81) continue; int nq = (op & 0x30) >> 4; uint32_t w[3]; int n = 0;
        if (nq == 3) { for (int j = 0; j < 3; j++) w[n++] = Q3[j][i3] & IDM; i3++; } else if (nq == 2) { for (int j = 0; j < 2; j++) w[n++] = Q2[j][i2] & IDM; i2++; } else if (nq == 1) { w[n++] = Q1[i1] & IDM; i1++; }
        for (int j = 0; j < n; j++) { uint32_t q = w[j];
            if ((int64_t)k < A) bef[q] = k; else if ((int64_t)k < B) { cnt[q]++; if (fst[q] < 0) fst[q] = k; lst[q] = k; } else if (aft[q] < 0) aft[q] = k; }
    }
    for (uint32_t q = 0; q < NQ; q++) printf("%u %lld %lld %lld %lld %lld\n", q, (long long)cnt[q], (long long)fst[q], (long long)lst[q], (long long)bef[q], (long long)aft[q]);
    return 0;
}
