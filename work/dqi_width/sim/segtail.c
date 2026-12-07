// segtail C.kmb SEGS : for each idle segment (w s e f l): c1 = first op after s writing w (CX/CCX target, X, R),
// r = first op after s reading w (control/source, SWAP, HMR, CZ/CCZ operand, CSWAP). Z on w is ignored (foldable).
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
    FILE *fs = fopen(argv[2], "r"); long n = 0; int64_t (*sg)[5] = malloc(sizeof(int64_t[5]) * 600000);
    while (fscanf(fs, "%lld %lld %lld %lld %lld", (long long *)&sg[n][0], (long long *)&sg[n][1], (long long *)&sg[n][2], (long long *)&sg[n][3], (long long *)&sg[n][4]) == 5) n++;
    // per wire list of segment indices ordered by s
    long *ord = malloc(n * sizeof(long)); for (long i = 0; i < n; i++) ord[i] = i;
    int cmp(const void *x, const void *y) { long a = *(long *)x, b = *(long *)y; if (sg[a][0] != sg[b][0]) return sg[a][0] < sg[b][0] ? -1 : 1; return sg[a][1] < sg[b][1] ? -1 : sg[a][1] > sg[b][1]; }
    qsort(ord, n, sizeof(long), cmp);
    long *hd0 = malloc(NQ * sizeof(long)), *tl = malloc(NQ * sizeof(long)); { long j = 0; for (uint32_t q = 0; q < NQ; q++) { hd0[q] = j; while (j < n && sg[ord[j]][0] == q) j++; tl[q] = j; } }
    int64_t *c1 = malloc(n * 8), *rr = malloc(n * 8); for (long i = 0; i < n; i++) c1[i] = rr[i] = -1;
    // active segments per wire: those with s <= k and r unset; process lazily: pointer lo[q] = first segment with r unset
    long *lo = malloc(NQ * sizeof(long)); memcpy(lo, hd0, NQ * sizeof(long));
    size_t i3 = 0, i2 = 0, i1 = 0;
    for (size_t k = 0; k < NOPS; k++) {
        uint8_t op = OPS[k]; if (op == 0x81) continue; uint8_t base = op & 0x7F; int nq = (op & 0x30) >> 4; uint32_t w[3]; int nn = 0;
        if (nq == 3) { for (int j = 0; j < 3; j++) w[nn++] = Q3[j][i3] & IDM; i3++; } else if (nq == 2) { for (int j = 0; j < 2; j++) w[nn++] = Q2[j][i2] & IDM; i2++; } else if (nq == 1) { w[nn++] = Q1[i1] & IDM; i1++; }
        for (int j = 0; j < nn; j++) { uint32_t q = w[j];
            int isw = 0, isr = 0;
            if (base == 0x10) { }
            else if ((base == 0x21 && j == 1) || (base == 0x31 && j == 2) || base == 0x11 || base == 0x12) isw = 1;
            else isr = 1;
            for (long t = lo[q]; t < tl[q]; t++) { long i = ord[t]; if (sg[i][1] > (int64_t)k) break;
                if (isw && c1[i] < 0) c1[i] = k;
                if (isr && rr[i] < 0) rr[i] = k; }
            while (lo[q] < tl[q] && rr[ord[lo[q]]] >= 0) lo[q]++;
        }
    }
    for (long i = 0; i < n; i++) printf("%lld %lld %lld %lld %lld %lld %lld\n", (long long)sg[i][0], (long long)sg[i][1], (long long)sg[i][2], (long long)sg[i][3], (long long)sg[i][4], (long long)c1[i], (long long)rr[i]);
    return 0;
}
