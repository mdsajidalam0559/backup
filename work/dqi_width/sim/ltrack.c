// ltrack C.kmb T0 T1 T2 W1,W2,... : exact windowed GF(2) linear tracking from T0.
// Atoms: 0 = const 1, 1+q = value of wire q at T0 (state before op T0), then one fresh atom per unconditioned CCX
// (the product of its two control forms), one opaque atom per nonlinear/conditioned write. Forms are exact.
// At T1 (state before op T1) for each listed wire w: its form, the product atoms it contains, whether each product's
// factors are T0-linear; membership in span(other wires) at T1 and at T2 of: the linear (T0) part, each factor, each product.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#define IDM 0x1FFFFFFFu
static int NW; static uint32_t NQ; static uint64_t **F; static int64_t natoms;
static int MAXA = 1 << 18;
static inline int words(void) { return (int)((natoms + 63) >> 6); }
static void fxor(uint64_t *a, const uint64_t *b) { int n = words(); for (int i = 0; i < n; i++) a[i] ^= b[i]; }
static int fzero(const uint64_t *a) { int n = words(); for (int i = 0; i < n; i++) if (a[i]) return 0; return 1; }
typedef struct { int64_t op; int lin; uint64_t fa[15], fb[15]; uint32_t qa, qb; } Prod;
static Prod *PR; static int64_t *ATOM_PROD;  // atom -> product index or -1
// span test: rows = forms of all wires except `ex` (plus const atom implicitly allowed since atom 0 is const 1: add unit row for atom 0)
typedef struct { uint64_t *rows; int *piv; int n; int nw; } Basis;
static void basis_build(Basis *B, uint64_t **forms, int ex) {
    int nw = words(); B->nw = nw; B->rows = malloc((size_t)(NQ + 1) * nw * 8); B->piv = malloc((NQ + 1) * sizeof(int)); B->n = 0;
    for (int r = -1; r < (int)NQ; r++) { if (r == ex) continue; uint64_t *row = B->rows + (size_t)B->n * nw;
        if (r < 0) { memset(row, 0, nw * 8); row[0] = 1; } else memcpy(row, forms[r], nw * 8);
        for (int j = 0; j < B->n; j++) { int p = B->piv[j]; if ((row[p >> 6] >> (p & 63)) & 1) { uint64_t *pv = B->rows + (size_t)j * nw; for (int i = 0; i < nw; i++) row[i] ^= pv[i]; } }
        int p = -1; for (int i = 0; i < nw; i++) if (row[i]) { p = i * 64 + __builtin_ctzll(row[i]); break; }
        if (p >= 0) { B->piv[B->n++] = p; } }
}
static int basis_has(Basis *B, const uint64_t *v0, int vlen) {
    int nw = B->nw; uint64_t *v = calloc(nw, 8); memcpy(v, v0, (vlen < nw ? vlen : nw) * 8);
    for (int j = 0; j < B->n; j++) { int p = B->piv[j]; if ((v[p >> 6] >> (p & 63)) & 1) { uint64_t *pv = B->rows + (size_t)j * nw; for (int i = 0; i < nw; i++) v[i] ^= pv[i]; } }
    int z = 1; for (int i = 0; i < nw; i++) if (v[i]) z = 0; free(v); return z;
}
int main(int argc, char **argv) {
    int fd = open(argv[1], O_RDONLY); struct stat st; fstat(fd, &st);
    const uint8_t *D = mmap(0, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    uint32_t hd[4]; memcpy(hd, D + 16, 16); NQ = hd[1]; uint32_t NB = hd[2];
    const uint8_t *OPS = 0; size_t NOPS = 0; const uint32_t *Q3[3], *Q2[2], *Q1, *BT, *CD;
    size_t pos = 104;
    while (pos < (size_t)st.st_size) { uint64_t pt, pl; memcpy(&pt, D + pos, 8); memcpy(&pl, D + pos + 8, 8); pos += 16; const void *p = D + pos;
        switch (pt) { case 1: OPS = p; NOPS = pl; break; case 2: Q3[0] = p; break; case 3: Q3[1] = p; break; case 4: Q3[2] = p; break; case 5: Q2[0] = p; break; case 6: Q2[1] = p; break; case 7: Q1 = p; break; case 8: BT = p; break; case 9: CD = p; break; }
        pos += pl; }
    int64_t T0 = atoll(argv[2]), T1 = atoll(argv[3]), T2 = atoll(argv[4]);
    if (getenv("MAXA")) MAXA = atoi(getenv("MAXA"));
    int nwl = 0; int wl[1024]; { char *e = strdup(argv[5]); for (char *t = strtok(e, ","); t; t = strtok(0, ",")) wl[nwl++] = atoi(t); }
    NW = MAXA / 64; F = malloc(NQ * sizeof(uint64_t *)); for (uint32_t q = 0; q < NQ; q++) F[q] = calloc(NW, 8);
    PR = malloc(sizeof(Prod) * 200000); int64_t npr = 0; ATOM_PROD = malloc(MAXA * 8); for (int i = 0; i < MAXA; i++) ATOM_PROD[i] = -1;
    natoms = 1 + NQ; for (uint32_t q = 0; q < NQ; q++) F[q][(1 + q) >> 6] |= 1ull << ((1 + q) & 63);
    uint64_t **F1 = malloc(NQ * sizeof(uint64_t *)); int64_t nat1 = 0;
    size_t i3 = 0, i2 = 0, i1 = 0, ib = 0, ic = 0; int depth = 0;
    // fast-forward operand indices to T0
    for (size_t k = 0; k < (size_t)T0; k++) { uint8_t op = OPS[k]; if (op == 0x81) { ic++; depth++; continue; } uint8_t base = op & 0x7F; int nq = (op & 0x30) >> 4;
        if (op & 0x80) ic++; if (base == 0x01) depth--; if (nq == 3) i3++; else if (nq == 2) i2++; else if (nq == 1) i1++; if ((base >= 0x40 && base <= 0x42) || base == 0x50) ib++; }
    fprintf(stderr, "depth at T0 %d\n", depth);
    #define NEWATOM() ({ if (natoms >= MAXA) { fprintf(stderr, "atoms full at op %zu\n", k); exit(7); } natoms++; natoms - 1; })
    #define SETOPQ(q) do { int64_t a_ = NEWATOM(); memset(F[q], 0, NW * 8); F[q][a_ >> 6] |= 1ull << (a_ & 63); } while (0)
    for (size_t k = T0; k <= (size_t)T2; k++) {
        if (k == (size_t)T1) { for (uint32_t q = 0; q < NQ; q++) { F1[q] = malloc(NW * 8); memcpy(F1[q], F[q], NW * 8); } nat1 = natoms; }
        if (k == (size_t)T2) break;
        uint8_t op = OPS[k];
        if (op == 0x81) { ic++; depth++; continue; }
        uint8_t base = op & 0x7F; int cnd = (op & 0x80) || depth > 0; if (op & 0x80) ic++;
        uint32_t a = 0, b = 0, c = 0; int nq = (op & 0x30) >> 4;
        if (nq == 3) { a = Q3[0][i3] & IDM; b = Q3[1][i3] & IDM; c = Q3[2][i3] & IDM; i3++; } else if (nq == 2) { a = Q2[0][i2] & IDM; b = Q2[1][i2] & IDM; i2++; } else if (nq == 1) { a = Q1[i1] & IDM; i1++; }
        if ((base >= 0x40 && base <= 0x42) || base == 0x50) ib++;
        switch (base) {
        case 0x01: depth--; break;
        case 0x11: if (cnd) SETOPQ(a); else F[a][0] ^= 1; break;
        case 0x12: if (cnd) SETOPQ(a); else memset(F[a], 0, NW * 8); break;
        case 0x21: if (cnd) { if (!fzero(F[a])) SETOPQ(b); } else fxor(F[b], F[a]); break;
        case 0x22: if (cnd) { SETOPQ(a); SETOPQ(b); } else { uint64_t *t = F[a]; F[a] = F[b]; F[b] = t; } break;
        case 0x31: if (cnd) { if (!(fzero(F[a]) || fzero(F[b]))) SETOPQ(c); }
            else if (fzero(F[a]) || fzero(F[b])) {}
            else { int64_t at = NEWATOM(); Prod *P = &PR[npr]; P->op = k; P->qa = a; P->qb = b; int lin = 1; for (int i = 15; i < NW; i++) if (F[a][i] | F[b][i]) lin = 0;
                if ((F[a][14] | F[b][14]) >> 5) lin = 0;  // atoms >= 901
                P->lin = lin; memcpy(P->fa, F[a], 15 * 8); memcpy(P->fb, F[b], 15 * 8); ATOM_PROD[at] = npr++; F[c][at >> 6] ^= 1ull << (at & 63); } break;
        case 0x32: if (cnd || 1) { SETOPQ(b); SETOPQ(c); } break;
        case 0x50: if (cnd) SETOPQ(a); else memset(F[a], 0, NW * 8); break;
        default: break;  // Z, CZ, CCZ, NEG, tags, bit ops: no wire change
        }
    }
    fprintf(stderr, "atoms %lld products %lld (at T1: %lld)\n", (long long)natoms, (long long)npr, (long long)nat1);
    for (int ii = 0; ii < nwl; ii++) { int w = wl[ii];
        const uint64_t *v = F1[w]; int nprod = 0, nopq = 0, alllin = 1; int64_t plist[64]; int np2 = 0;
        for (int64_t at = 901; at < nat1; at++) if ((v[at >> 6] >> (at & 63)) & 1) { if (ATOM_PROD[at] >= 0) { nprod++; if (np2 < 64) plist[np2++] = at; if (!PR[ATOM_PROD[at]].lin) alllin = 0; } else { nopq++; alllin = 0; } }
        int lt0 = 0; for (int at = 0; at < 901; at++) lt0 += (v[at >> 6] >> (at & 63)) & 1;
        printf("W %d t0lin %d products %d opaque %d factors_all_t0linear %d", w, lt0, nprod, nopq, alllin);
        if (alllin && nprod <= 64) {
            uint64_t lin[15]; memcpy(lin, v, 15 * 8); lin[14] &= (1ull << 5) - 1;
            for (int pass = 0; pass < 2; pass++) { Basis B; basis_build(&B, pass ? F : F1, w);
                int okl = basis_has(&B, lin, 15), okf = 0, okp = 0;
                for (int j = 0; j < np2; j++) { Prod *P = &PR[ATOM_PROD[plist[j]]]; okf += basis_has(&B, P->fa, 15) && basis_has(&B, P->fb, 15);
                    uint64_t *u = calloc(NW, 8); u[plist[j] >> 6] = 1ull << (plist[j] & 63); okp += basis_has(&B, u, NW); free(u); }
                printf(" | %s lin %d factors_ok %d/%d prod_in_span %d", pass ? "T2" : "T1", okl, okf, np2, okp); free(B.rows); free(B.piv); }
            // quadratic analysis over T0 atoms 1..900: B = sum fa fb^T + fb fa^T (off-diagonal), linear part lf
            { static uint64_t Bm[901][15]; memset(Bm, 0, sizeof Bm); uint64_t lf[15]; memcpy(lf, lin, 15 * 8);
              for (int j = 0; j < np2; j++) { Prod *P = &PR[ATOM_PROD[plist[j]]]; int a0 = P->fa[0] & 1, b0 = P->fb[0] & 1;
                for (int i = 1; i < 901; i++) { int ai = (P->fa[i >> 6] >> (i & 63)) & 1, bi = (P->fb[i >> 6] >> (i & 63)) & 1;
                    if (ai) for (int x = 0; x < 15; x++) Bm[i][x] ^= P->fb[x]; if (bi) for (int x = 0; x < 15; x++) Bm[i][x] ^= P->fa[x];
                    if (ai && bi) lf[i >> 6] ^= 1ull << (i & 63); }
                if (a0) for (int x = 0; x < 15; x++) lf[x] ^= P->fb[x]; if (b0) for (int x = 0; x < 15; x++) lf[x] ^= P->fa[x]; if (a0 && b0) lf[0] ^= 1; }
              for (int i = 1; i < 901; i++) { Bm[i][0] &= ~1ull; Bm[i][i >> 6] &= ~(1ull << (i & 63)); }  // drop const column and diagonal
              // fix: diagonal of fa fb^T + fb fa^T is 2 fa_i fb_i = 0, so clearing it is exact; const col -> already moved to lf
              static uint64_t R[901][15]; int nr = 0;  // row basis of B
              for (int i = 1; i < 901; i++) { uint64_t r[15]; memcpy(r, Bm[i], 120); int z = 1; for (int x = 0; x < 15; x++) if (r[x]) z = 0; if (z) continue;
                for (int j = 0; j < nr; j++) { int pj = -1; for (int x = 0; x < 15; x++) if (R[j][x]) { pj = x * 64 + __builtin_ctzll(R[j][x]); break; } if ((r[pj >> 6] >> (pj & 63)) & 1) for (int x = 0; x < 15; x++) r[x] ^= R[j][x]; }
                z = 1; for (int x = 0; x < 15; x++) if (r[x]) z = 0; if (!z) { /* keep reduced row; ensure pivot = lowest bit unique */ memcpy(R[nr++], r, 120); } }
              printf(" | Qrank %d", nr);
              if (getenv("LT_ROWS")) { static FILE *fr = 0; if (!fr) fr = fopen(getenv("LT_ROWS"), "wb"); int32_t h2[2] = {w, nr}; fwrite(h2, 4, 2, fr); for (int j = 0; j < nr; j++) fwrite(R[j], 8, 15, fr); fwrite(lf, 8, 15, fr); if (getenv("LT_BM")) fwrite(Bm, 8, 901 * 15, fr); fflush(fr); }
              for (int pass = 0; pass < 2; pass++) { Basis B; basis_build(&B, pass ? F : F1, w); int ok = 0; for (int j = 0; j < nr; j++) ok += basis_has(&B, R[j], 15);
                printf(" %s rows_in_span %d/%d lfull %d", pass ? "T2" : "T1", ok, nr, basis_has(&B, lf, 15)); free(B.rows); free(B.piv); } }
            printf(" | ccx ops"); for (int j = 0; j < np2 && j < 8; j++) printf(" %lld", (long long)PR[ATOM_PROD[plist[j]]].op);
        }
        printf("\n");
    }
    return 0;
}
