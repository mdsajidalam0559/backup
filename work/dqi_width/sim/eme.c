// eme C.kmb IV SEGS : classify the "tail" of each idle segment (w s e ...) = ops touching w from e until w's next
// ANF-zero interval starts. status: LIN (only CX x->w, optional Z w before first CX), HMRE (CX x->w then final HMR w),
// BAD (anything else: w used as control, CCX target, SWAP, ...). Output: w s e z status ncx nz depth_at_s
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#define IDM 0x1FFFFFFFu
typedef struct { uint32_t q; uint64_t s, e; } __attribute__((packed)) IV;
static int cmpiv(const void *a, const void *b) { const IV *x = a, *y = b; if (x->q != y->q) return x->q < y->q ? -1 : 1; return x->s < y->s ? -1 : x->s > y->s; }
int main(int argc, char **argv) {
    int fd = open(argv[1], O_RDONLY); struct stat st; fstat(fd, &st);
    const uint8_t *D = mmap(0, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    uint32_t hd[4]; memcpy(hd, D + 16, 16); uint32_t NQ = hd[1];
    const uint8_t *OPS = 0; size_t NOPS = 0; const uint32_t *Q3[3], *Q2[2], *Q1;
    size_t pos = 104;
    while (pos < (size_t)st.st_size) { uint64_t pt, pl; memcpy(&pt, D + pos, 8); memcpy(&pl, D + pos + 8, 8); pos += 16; const void *p = D + pos;
        switch (pt) { case 1: OPS = p; NOPS = pl; break; case 2: Q3[0] = p; break; case 3: Q3[1] = p; break; case 4: Q3[2] = p; break; case 5: Q2[0] = p; break; case 6: Q2[1] = p; break; case 7: Q1 = p; break; }
        pos += pl; }
    FILE *fi = fopen(argv[2], "rb"); fseek(fi, 0, SEEK_END); long niv = ftell(fi) / 20; fseek(fi, 0, SEEK_SET); IV *iv = malloc(niv * 20); if (fread(iv, 20, niv, fi) != (size_t)niv) return 3;
    qsort(iv, niv, 20, cmpiv); long *ivs = malloc((NQ + 1) * sizeof(long)); { long j = 0; for (uint32_t q = 0; q <= NQ; q++) { while (j < niv && iv[j].q < q) j++; ivs[q] = j; } }
    // segments sorted by (w, s)
    FILE *fs = fopen(argv[3], "r"); long nseg = 0, cap = 1 << 20; int64_t (*sg)[5] = malloc(cap * 40);
    while (fscanf(fs, "%lld %lld %lld %lld %lld", (long long *)&sg[nseg][0], (long long *)&sg[nseg][1], (long long *)&sg[nseg][2], (long long *)&sg[nseg][3], (long long *)&sg[nseg][4]) == 5) nseg++;
    // per wire: pending segment index whose tail starts at e (segments of one wire are disjoint & increasing)
    // build per-wire queues of segment indices sorted by e
    long *order = malloc(nseg * sizeof(long)); for (long i = 0; i < nseg; i++) order[i] = i;
    // simple: counting sort by wire then they are already increasing in s within wire if input sorted by time; sort by (w,e)
    int cmpi(const void *a, const void *b) { long x = *(const long *)a, y = *(const long *)b; if (sg[x][0] != sg[y][0]) return sg[x][0] < sg[y][0] ? -1 : 1; return sg[x][2] < sg[y][2] ? -1 : sg[x][2] > sg[y][2]; }
    qsort(order, nseg, sizeof(long), cmpi);
    long *qhead = malloc(NQ * sizeof(long)), *qend = malloc(NQ * sizeof(long)); for (uint32_t q = 0; q < NQ; q++) qhead[q] = qend[q] = 0;
    { long j = 0; for (uint32_t q = 0; q < NQ; q++) { qhead[q] = j; while (j < nseg && sg[order[j]][0] == q) j++; qend[q] = j; } }
    // tail state per wire
    long *act = malloc(NQ * sizeof(long)); int64_t *zt = malloc(NQ * 8); int *ncx = calloc(NQ, 4), *nz = calloc(NQ, 4), *bad = calloc(NQ, 4), *hm = calloc(NQ, 4);
    for (uint32_t q = 0; q < NQ; q++) act[q] = -1;
    int depth = 0; size_t i3 = 0, i2 = 0, i1 = 0;
    int64_t *dep_s = calloc(nseg, 8);
    // depth at s for each seg: compute via sweep of s-sorted list (segments input order is by touch time e); do second structure
    for (size_t k = 0; k < NOPS; k++) {
        uint8_t op = OPS[k]; if (op == 0x81) { depth++; continue; } uint8_t base = op & 0x7F; if (base == 0x01) { depth--; continue; }
        int nq = (op & 0x30) >> 4; uint32_t w[3] = {0, 0, 0}; int n = 0;
        if (nq == 3) { for (int j = 0; j < 3; j++) w[n++] = Q3[j][i3] & IDM; i3++; } else if (nq == 2) { for (int j = 0; j < 2; j++) w[n++] = Q2[j][i2] & IDM; i2++; } else if (nq == 1) { w[n++] = Q1[i1] & IDM; i1++; }
        for (int j = 0; j < n; j++) { uint32_t q = w[j]; if (j > 0 && w[j] == w[0]) continue;
            while (qhead[q] < qend[q] && sg[order[qhead[q]]][2] < (int64_t)k) { long si = order[qhead[q]++]; printf("%u %lld %lld -1 STALE 0 0 0\n", q, (long long)sg[si][1], (long long)sg[si][2]); }
            if (act[q] >= 0 && qhead[q] < qend[q] && sg[order[qhead[q]]][2] == (int64_t)k) { long si = order[qhead[q]++]; printf("%u %lld %lld -1 SUB%ld 0 0 0\n", q, (long long)sg[si][1], (long long)sg[si][2], act[q]); }
            // start tail if a segment of q ends at k
            if (act[q] < 0 && qhead[q] < qend[q] && sg[order[qhead[q]]][2] == (int64_t)k) {
                long si = order[qhead[q]++]; act[q] = si; ncx[q] = nz[q] = bad[q] = hm[q] = 0;
                // next zero interval start >= k
                zt[q] = -1; for (long t = ivs[q]; t < ivs[q + 1]; t++) if ((int64_t)iv[t].s > (int64_t)k) { zt[q] = iv[t].s; break; } }
            if (act[q] >= 0 && !bad[q]) {
                if (base == 0x21 && j == 1 && w[0] != q) ncx[q]++;
                else if (base == 0x10 && ncx[q] == 0) nz[q]++;
                else if (base == 0x50 && (int64_t)k + 1 == zt[q]) hm[q] = 1;
                else bad[q] = 1;
            }
        }
        // finish tails whose zero time is k+1
        for (int j = 0; j < n; j++) { uint32_t q = w[j]; if (act[q] >= 0 && (bad[q] || zt[q] == (int64_t)k + 1 || zt[q] < 0)) {
                long si = act[q]; printf("%u %lld %lld %lld %s %d %d %d\n", q, (long long)sg[si][1], (long long)sg[si][2], (long long)zt[q], bad[q] ? "BAD" : hm[q] ? "HMRE" : "LIN", ncx[q], nz[q], (int)dep_s[si]);
                act[q] = -1; } }
    }
    return 0;
}
