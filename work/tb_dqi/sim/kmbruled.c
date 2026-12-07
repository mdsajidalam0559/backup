// kmbsym: symbolic (hashed GF(2) linear-form) pass over a .kmb to find Toffoli-like gates that are
// provably dead (control product identically 0), linear (product collapses to a linear form), or
// recomputations of a product already held by a live qubit (replace with CX / CZ).
// Forms: 128-bit XOR-homomorphic hashes of sums of atoms; atoms = inputs, HMR outcomes, canonical products.
// Usage: kmbsym CIRCUIT.kmb OUT.tsv
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define IDM 0x1FFFFFFFu
typedef struct { uint64_t a, b; } F;
static inline F fx(F x, F y) { F r = {x.a ^ y.a, x.b ^ y.b}; return r; }
static inline int feq(F x, F y) { return x.a == y.a && x.b == y.b; }
static inline int fz(F x) { return !(x.a | x.b); }
static uint64_t sm(uint64_t x) { x += 0x9E3779B97F4A7C15ull; x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull; x = (x ^ (x >> 27)) * 0x94D049BB133111EBull; return x ^ (x >> 31); }
static uint64_t ctr = 1;
static F fresh(void) { F r = {sm(ctr * 2 + 0x1111), sm(ctr * 2 + 1 + 0x7777777)}; ctr++; return r; }
static F ONE;
static int lt(F x, F y) { return x.a < y.a || (x.a == y.a && x.b < y.b); }
static F prod(F x, F y) {
    F z = {0, 0};
    if (fz(x) || fz(y)) return z;
    if (feq(x, ONE)) return y;
    if (feq(y, ONE)) return x;
    if (feq(x, y)) return x;
    if (feq(fx(x, y), ONE)) return z;
    if (lt(y, x)) { F t = x; x = y; y = t; }
    F r = {sm(x.a ^ sm(y.a ^ 0xABCDEF) ^ sm(x.b + 3)), sm(y.b ^ sm(x.a + 0x55) ^ sm(y.a ^ 0x31337))};
    return r;
}


typedef struct { int valid; uint64_t k; uint32_t a, b; F fa, fb; } PW;
static int inspan(F *vec, int n, F t, int *used, int *nused) {
    // Gaussian elimination over GF(2)^128; returns 1 if t in span; used[] gets indices combining to t
    static F basis[2048]; static uint64_t comb[2048][16]; int nb = 0;  // comb: bitset over n<=1024 inputs
    static int piv[2048];
    for (int i = 0; i < n; i++) {
        F v = vec[i]; uint64_t cmb[16] = {0}; cmb[i / 64] |= 1ull << (i % 64);
        for (int j = 0; j < nb; j++) { int p = piv[j]; uint64_t bit = p < 64 ? (v.a >> p) & 1 : (v.b >> (p - 64)) & 1;
            if (bit) { v.a ^= basis[j].a; v.b ^= basis[j].b; for (int w = 0; w < 16; w++) cmb[w] ^= comb[j][w]; } }
        if (!(v.a | v.b)) continue;
        int p = v.a ? __builtin_ctzll(v.a) : 64 + __builtin_ctzll(v.b);
        basis[nb] = v; piv[nb] = p; memcpy(comb[nb], cmb, sizeof cmb); nb++;
    }
    F v = t; uint64_t cmb[16] = {0};
    for (int j = 0; j < nb; j++) { int p = piv[j]; uint64_t bit = p < 64 ? (v.a >> p) & 1 : (v.b >> (p - 64)) & 1;
        if (bit) { v.a ^= basis[j].a; v.b ^= basis[j].b; for (int w = 0; w < 16; w++) cmb[w] ^= comb[j][w]; } }
    if (v.a | v.b) return 0;
    *nused = 0; for (int i = 0; i < n; i++) if (cmb[i / 64] >> (i % 64) & 1) used[(*nused)++] = i;
    return 1;
}
int main(int argc, char **argv) {
    int fd = open(argv[1], O_RDONLY); struct stat st; fstat(fd, &st);
    const uint8_t *D = mmap(0, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    uint32_t hd[4]; memcpy(hd, D + 16, 16); uint32_t NQ = hd[1], NB = hd[2];
    const uint8_t *OPS = 0; size_t NOPS = 0; const uint32_t *Q3[3], *Q2[2], *Q1 = 0, *BT = 0, *CD = 0;
    size_t pos = 104;
    F *qh = calloc(NQ, sizeof(F)), *bh = calloc(NB, sizeof(F));
    ONE = fresh();
    while (pos < (size_t)st.st_size) {
        uint64_t pt, pl; memcpy(&pt, D + pos, 8); memcpy(&pl, D + pos + 8, 8); pos += 16;
        const uint8_t *p = D + pos;
        switch (pt) {
        case 0: { uint32_t nl, rl; memcpy(&nl, p, 4); memcpy(&rl, p + 4, 4);
            for (uint32_t i = 0; i < rl; i++) { uint32_t id; memcpy(&id, p + 8 + nl + 4 * i, 4);
                if (id >> 31) qh[id & IDM] = fresh(); else bh[id & IDM] = fresh(); } } break;
        case 1: OPS = p; NOPS = pl; break;
        case 2: Q3[0] = (const uint32_t *)p; break; case 3: Q3[1] = (const uint32_t *)p; break; case 4: Q3[2] = (const uint32_t *)p; break;
        case 5: Q2[0] = (const uint32_t *)p; break; case 6: Q2[1] = (const uint32_t *)p; break;
        case 7: Q1 = (const uint32_t *)p; break; case 8: BT = (const uint32_t *)p; break; case 9: CD = (const uint32_t *)p; break;
        }
        pos += pl;
    }
    FILE *fo = fopen(argv[2], "w");
    PW *pw = calloc(NQ, sizeof(PW));
    F stk[1024]; int depth = 0; stk[0] = ONE;
    size_t i3 = 0, i2 = 0, i1 = 0, ib = 0, ic = 0; long ncand = 0, nchk = 0;
    F *vec = malloc(NQ * sizeof(F)); int *idx = malloc(NQ * sizeof(int)), *used = malloc(NQ * sizeof(int));
#define RD(q) (pw[q].valid = 0)
    for (size_t k = 0; k < NOPS; k++) {
        uint8_t op = OPS[k];
        if (op == 0x81) { F c = bh[CD[ic++] & IDM]; stk[depth + 1] = prod(stk[depth], c); depth++; continue; }
        uint8_t base = op & 0x7F; F m = stk[depth]; int condop = 0;
        if (op & 0x80) { m = prod(m, bh[CD[ic++] & IDM]); condop = 1; }
        int cnd = condop || depth > 0;
        switch (base) {
        case 0x00: case 0x06: case 0x07: break;
        case 0x01: depth--; break;
        case 0x10: { uint32_t a = Q1[i1++] & IDM; RD(a); } break;
        case 0x11: { uint32_t a = Q1[i1++] & IDM; qh[a] = fx(qh[a], m); } break;
        case 0x12: { uint32_t a = Q1[i1++] & IDM; RD(a); qh[a] = fx(qh[a], prod(m, qh[a])); } break;
        case 0x20: { uint32_t a = Q2[0][i2] & IDM, b = Q2[1][i2] & IDM; i2++; RD(a); RD(b); } break;
        case 0x21: { uint32_t a = Q2[0][i2] & IDM, b = Q2[1][i2] & IDM; i2++; RD(a); qh[b] = fx(qh[b], prod(m, qh[a])); } break;
        case 0x22: { uint32_t a = Q2[0][i2] & IDM, b = Q2[1][i2] & IDM; i2++; RD(a); RD(b); F d = prod(m, fx(qh[a], qh[b])); qh[a] = fx(qh[a], d); qh[b] = fx(qh[b], d); } break;
        case 0x30: { uint32_t a = Q3[0][i3] & IDM, b = Q3[1][i3] & IDM, c = Q3[2][i3] & IDM; i3++; RD(a); RD(b); RD(c); } break;
        case 0x32: { uint32_t a = Q3[0][i3] & IDM, b = Q3[1][i3] & IDM, c = Q3[2][i3] & IDM; i3++; RD(a); RD(b); RD(c);
            F d = prod(prod(m, qh[a]), fx(qh[b], qh[c])); qh[b] = fx(qh[b], d); qh[c] = fx(qh[c], d); } break;
        case 0x31: { uint32_t a = Q3[0][i3] & IDM, b = Q3[1][i3] & IDM, c = Q3[2][i3] & IDM; i3++; RD(a); RD(b);
            if (!cnd && pw[c].valid) {
                PW *P = &pw[c]; F fa2 = qh[a], fb2 = qh[b];
                // shared control: one of (fa, fb) equals one of (fa2, fb2)
                int s1 = -1, s2 = -1;
                if (feq(P->fa, fa2)) { s1 = 0; s2 = 0; } else if (feq(P->fa, fb2)) { s1 = 0; s2 = 1; } else if (feq(P->fb, fa2)) { s1 = 1; s2 = 0; } else if (feq(P->fb, fb2)) { s1 = 1; s2 = 1; }
                if (s1 >= 0) {
                    F v1 = s1 == 0 ? P->fb : P->fa; uint32_t v2w = s2 == 0 ? b : a;
                    int n = 0; for (uint32_t q = 0; q < NQ; q++) if (q != v2w && q != c && !fz(qh[q])) { vec[n] = qh[q]; idx[n] = q; n++; }
                    int nu = 0; nchk++;
                    if (n <= 1024 && inspan(vec, n, fx(v1, qh[v2w]), used, &nu)) {
                        // CX the 'used' wires into v2 makes v2 hold v1 xor v2 ... we need v2' = v1 + v2: target delta = v1 (forms add)
                        fprintf(fo, "%llu\t%zu\t%u\t%u\t%u\t%d", (unsigned long long)P->k, k, a, b, c, nu);
                        for (int i = 0; i < nu; i++) fprintf(fo, "\t%u", idx[used[i]]);
                        fprintf(fo, "\n"); ncand++;
                    }
                }
            }
            F p = prod(qh[a], qh[b]);
            qh[c] = fx(qh[c], prod(m, p));
            if (!cnd) { pw[c].valid = 1; pw[c].k = k; pw[c].a = a; pw[c].b = b; pw[c].fa = qh[a]; pw[c].fb = qh[b]; } else RD(c);
        } break;
        case 0x40: { uint32_t b = BT[ib++] & IDM; bh[b] = fx(bh[b], prod(m, bh[b])); } break;
        case 0x41: { uint32_t b = BT[ib++] & IDM; bh[b] = fx(bh[b], prod(m, fx(bh[b], ONE))); } break;
        case 0x42: { uint32_t b = BT[ib++] & IDM; bh[b] = fx(bh[b], m); } break;
        case 0x50: { uint32_t a = Q1[i1++] & IDM, b = BT[ib++] & IDM; F r = fresh(); RD(a);
            bh[b] = fx(bh[b], prod(m, fx(bh[b], r))); qh[a] = fx(qh[a], prod(m, qh[a])); } break;
        default: fprintf(stderr, "op %02x\n", op); return 5;
        }
    }
    fclose(fo);
    printf("rule-D checks %ld, candidates %ld\n", nchk, ncand);
    return 0;
}
