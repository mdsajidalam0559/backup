// kmbdead: generalized dead-write scan. A CCX (any condition context) whose target t is afterwards only
// XOR-written (X/CX/CCX target) and then HMR'd (unconditioned, depth 0), with a, b and the CCX's condition
// bits not written in between and t not read in between. Rewrite: drop CCX; after the HMR,
// [PUSH conds] CZ a b if hmrbit [POP]. Saves the CCX's executed count.
// Also reports CCX whose target is next touched by an unconditioned depth-0 R (value discarded) for info.
// Usage: kmbdead CIRCUIT.kmb OUT.tsv
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#define IDM 0x1FFFFFFFu
#define MAXC 8
typedef struct { size_t k, ti; uint32_t a, b; uint64_t va, vb, rt; int nc; uint32_t cb[MAXC]; uint64_t cv[MAXC]; int depth, own; } Cand;
typedef struct { Cand *v; int n, cap; } Vec;
static uint64_t *qw, *qr, *bw;  // write/read versions
static Vec *pend;
static void push(Vec *v, Cand c) { if (v->n == v->cap) { v->cap = v->cap ? 2 * v->cap : 4; v->v = realloc(v->v, v->cap * sizeof(Cand)); } v->v[v->n++] = c; }
int main(int argc, char **argv) {
    int fd = open(argv[1], O_RDONLY); struct stat st; fstat(fd, &st);
    const uint8_t *D = mmap(0, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    uint32_t hd[4]; memcpy(hd, D + 16, 16); uint32_t NQ = hd[1], NB = hd[2];
    const uint8_t *OPS = 0; size_t NOPS = 0; const uint32_t *Q3[3], *Q2[2], *Q1 = 0, *BT = 0, *CD = 0;
    size_t pos = 104;
    while (pos < (size_t)st.st_size) {
        uint64_t pt, pl; memcpy(&pt, D + pos, 8); memcpy(&pl, D + pos + 8, 8); pos += 16;
        const uint32_t *p = (const uint32_t *)(D + pos);
        switch (pt) { case 1: OPS = D + pos; NOPS = pl; break; case 2: Q3[0] = p; break; case 3: Q3[1] = p; break; case 4: Q3[2] = p; break;
        case 5: Q2[0] = p; break; case 6: Q2[1] = p; break; case 7: Q1 = p; break; case 8: BT = p; break; case 9: CD = p; break; }
        pos += pl;
    }
    qw = calloc(NQ, 8); qr = calloc(NQ, 8); bw = calloc(NB, 8); pend = calloc(NQ, sizeof(Vec));
    uint32_t stk[1024]; int depth = 0;
    size_t i3 = 0, i2 = 0, i1 = 0, ib = 0, ic = 0, ti = 0;
    FILE *fo = fopen(argv[2], "w");
    long nsite = 0;
#define RD(q) (qr[q]++)
#define WR(q) (qw[q]++)
#define KILL(q) (pend[q].n = 0)
    for (size_t k = 0; k < NOPS; k++) {
        uint8_t op = OPS[k];
        if (op == 0x81) { stk[depth++] = CD[ic++] & IDM; continue; }
        uint8_t base = op & 0x7F; int own = -1;
        if (op & 0x80) own = CD[ic++] & IDM;
        switch (base) {
        case 0x01: depth--; break;
        case 0x00: case 0x06: case 0x07: break;
        case 0x10: { uint32_t a = Q1[i1++] & IDM; RD(a); } break;
        case 0x11: { uint32_t a = Q1[i1++] & IDM; WR(a); } break;          // XOR write: keeps pending on a
        case 0x12: { uint32_t a = Q1[i1++] & IDM; WR(a); KILL(a); } break;
        case 0x20: { uint32_t a = Q2[0][i2] & IDM, b = Q2[1][i2] & IDM; i2++; RD(a); RD(b); } break;
        case 0x21: { uint32_t a = Q2[0][i2] & IDM, b = Q2[1][i2] & IDM; i2++; RD(a); WR(b); } break;
        case 0x22: { uint32_t a = Q2[0][i2] & IDM, b = Q2[1][i2] & IDM; i2++; RD(a); RD(b); WR(a); WR(b); KILL(a); KILL(b); } break;
        case 0x30: { uint32_t a = Q3[0][i3] & IDM, b = Q3[1][i3] & IDM, c = Q3[2][i3] & IDM; i3++; ti++; RD(a); RD(b); RD(c); } break;
        case 0x32: { uint32_t a = Q3[0][i3] & IDM, b = Q3[1][i3] & IDM, c = Q3[2][i3] & IDM; i3++; ti++; RD(a); RD(b); RD(c); WR(b); WR(c); KILL(b); KILL(c); } break;
        case 0x31: { uint32_t a = Q3[0][i3] & IDM, b = Q3[1][i3] & IDM, c = Q3[2][i3] & IDM; i3++;
            RD(a); RD(b);
            Cand cd = {k, ti, a, b, 0, 0, 0, 0, {0}, {0}, depth, own};
            int nc = depth + (own >= 0);
            if (nc <= MAXC) {
                for (int i = 0; i < depth; i++) { cd.cb[i] = stk[i]; cd.cv[i] = bw[stk[i]]; }
                if (own >= 0) { cd.cb[depth] = own; cd.cv[depth] = bw[own]; }
                cd.nc = nc; cd.va = qw[a]; cd.vb = qw[b];
                WR(c); cd.rt = qr[c];
                push(&pend[c], cd);
            } else WR(c);
            ti++; } break;
        case 0x40: case 0x41: case 0x42: { uint32_t b = BT[ib++] & IDM; bw[b]++; } break;
        case 0x50: { uint32_t a = Q1[i1++] & IDM, b = BT[ib++] & IDM;
            if (depth == 0 && own < 0) {
                for (int j = 0; j < pend[a].n; j++) { Cand *c = &pend[a].v[j]; int ok = c->rt == qr[a] && qw[c->a] == c->va && qw[c->b] == c->vb && c->a != a && c->b != a;
                    for (int i = 0; i < c->nc && ok; i++) ok = bw[c->cb[i]] == c->cv[i] && c->cb[i] != b;
                    if (ok) { fprintf(fo, "%zu\t%zu\t%zu\t%u\t%u\t%d\t%d\n", c->ti, c->k, k, c->a, c->b, c->depth, c->own); nsite++; } }
            }
            bw[b]++; WR(a); KILL(a); } break;
        default: fprintf(stderr, "op %02x\n", op); return 5;
        }
    }
    fclose(fo);
    printf("sites %ld\n", nsite);
    return 0;
}
