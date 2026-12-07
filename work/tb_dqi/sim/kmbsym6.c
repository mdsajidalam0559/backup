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

#define MT (1u << 21)
typedef struct { F h; uint8_t n; F f[16]; } MON;
static MON *mt; static long nmon = 0;
static uint64_t mh(F f) { return (f.a ^ (f.b * 0x9E3779B97F4A7C15ull)) & (MT - 1); }
static MON *mget(F h) { uint64_t i = mh(h); while (mt[i].n) { if (feq(mt[i].h, h)) return &mt[i]; i = (i + 1) & (MT - 1); } return 0; }
static void mput(F h, F *f, int n) { uint64_t i = mh(h); while (mt[i].n) { if (feq(mt[i].h, h)) return; i = (i + 1) & (MT - 1); } mt[i].h = h; mt[i].n = n; memcpy(mt[i].f, f, n * sizeof(F)); nmon++; }
static F prod2(F x, F y) {  // non-decomposable pair atom (for classical / mask products)
    F z = {0, 0};
    if (fz(x) || fz(y)) return z; if (feq(x, ONE)) return y; if (feq(y, ONE)) return x; if (feq(x, y)) return x; if (feq(fx(x, y), ONE)) return z;
    if (lt(y, x)) { F t = x; x = y; y = t; }
    F r = {sm(x.a ^ sm(y.a ^ 0xABCDEF) ^ sm(x.b + 3)), sm(y.b ^ sm(x.a + 0x55) ^ sm(y.a ^ 0x31337))}; return r;
}
static F prod(F x, F y) {  // monomial-set canonical product (associative, commutative, idempotent)
    F z = {0, 0};
    if (fz(x) || fz(y)) return z; if (feq(x, ONE)) return y; if (feq(y, ONE)) return x; if (feq(x, y)) return x; if (feq(fx(x, y), ONE)) return z;
    F s[40]; int n = 0;
    MON *mx = mget(x), *my = mget(y);
    if (mx) { memcpy(s, mx->f, mx->n * sizeof(F)); n = mx->n; } else s[n++] = x;
    if (my) { memcpy(s + n, my->f, my->n * sizeof(F)); n += my->n; } else s[n++] = y;
    // sort, dedupe
    for (int i = 1; i < n; i++) { F t = s[i]; int j = i - 1; while (j >= 0 && lt(t, s[j])) { s[j + 1] = s[j]; j--; } s[j + 1] = t; }
    int m = 0; for (int i = 0; i < n; i++) if (m == 0 || !feq(s[i], s[m - 1])) s[m++] = s[i];
    for (int i = 0; i < m; i++) for (int j = i + 1; j < m; j++) if (feq(fx(s[i], s[j]), ONE)) return z;
    if (m == 1) return s[0];
    if (m > 16) return prod2(x, y);
    uint64_t a = 0x1234567, b = 0x7654321;
    for (int i = 0; i < m; i++) { a = sm(a ^ s[i].a); b = sm(b ^ s[i].b ^ (a << 1)); }
    F r = {a, b}; mput(r, s, m); return r;
}

#define HT (1u << 22)
typedef struct { F f; uint64_t k; uint32_t q; int used; } HE;
static HE *ht; static FILE *fm;
static uint64_t hidx(F f) { return (f.a ^ (f.b * 0x9E3779B97F4A7C15ull)) & (HT - 1); }
static void ht_put(F f, uint64_t k, uint32_t q) { uint64_t h = hidx(f); while (ht[h].used && !(feq(ht[h].f, f))) h = (h + 1) & (HT - 1); ht[h].f = f; ht[h].k = k; ht[h].q = q; ht[h].used = 1; }
static uint64_t CURK;
static void chk(uint32_t q, F f) { if (fz(f)) return; uint64_t h = hidx(f); while (ht[h].used) { if (feq(ht[h].f, f)) { if (ht[h].used == 1) { fprintf(fm, "%llu\t%u\t%llu\t%u\n", (unsigned long long)ht[h].k, ht[h].q, (unsigned long long)CURK, q); ht[h].used = 2; } return; } h = (h + 1) & (HT - 1); }
    F g = fx(f, ONE); h = hidx(g); while (ht[h].used) { if (feq(ht[h].f, g)) { if (ht[h].used == 1) { fprintf(fm, "%llu\t%u\t%llu\t%u\tneg\n", (unsigned long long)ht[h].k, ht[h].q, (unsigned long long)CURK, q); ht[h].used = 2; } return; } h = (h + 1) & (HT - 1); } }
static uint8_t *okh;
int main(int argc, char **argv) {
    ht = calloc(HT, sizeof(HE)); fm = fopen(argc > 3 ? argv[3] : "/dev/null", "w");
    okh = calloc(90000000, 1); if (argc > 4) { FILE *fl = fopen(argv[4], "r"); unsigned long long kk; char ln[256]; while (fgets(ln, sizeof ln, fl)) if (sscanf(ln, "%llu", &kk) == 1) okh[kk] = 1; fclose(fl); }
    int fd = open(argv[1], O_RDONLY); struct stat st; fstat(fd, &st);
    const uint8_t *D = mmap(0, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    uint32_t hd[4]; memcpy(hd, D + 16, 16); uint32_t NQ = hd[1], NB = hd[2], NR = hd[3];
    const uint8_t *OPS = 0; size_t NOPS = 0; const uint32_t *Q3[3], *Q2[2], *Q1 = 0, *BT = 0, *CD = 0;
    size_t pos = 104;
    F *qh = calloc(NQ, sizeof(F)), *bh = calloc(NB, sizeof(F));
    ONE = fresh(); mt = calloc(MT, sizeof(MON));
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
    (void)NR;
    FILE *fo = fopen(argv[2], "w");
    long prk[256]; int prq[256]; int npr = 0;
    if (getenv("PROBES")) { char *e = strdup(getenv("PROBES")); for (char *t = strtok(e, ","); t; t = strtok(0, ",")) { long kk; int qq; if (sscanf(t, "%ld:%d", &kk, &qq) == 2) { prk[npr] = kk; prq[npr] = qq; npr++; } } }
    enum { MAXD = 512 };
    F stk[MAXD + 1]; int depth = 0; stk[0] = ONE;
    size_t i3 = 0, i2 = 0, i1 = 0, ib = 0, ic = 0, ti = 0;
    long ndead = 0, nlin = 0, ncopy = 0;
    for (size_t k = 0; k < NOPS; k++) {
        uint8_t op = OPS[k]; CURK = k;
        for (int pi = 0; pi < npr; pi++) if ((size_t)prk[pi] == k) fprintf(stderr, "probe %zu q%d %016llx%016llx\n", k, prq[pi], (unsigned long long)qh[prq[pi]].a, (unsigned long long)qh[prq[pi]].b);
        if (op == 0x81) { F c = bh[CD[ic++] & IDM]; stk[depth + 1] = prod2(stk[depth], c); depth++; continue; }
        uint8_t base = op & 0x7F;
        F m = stk[depth];
        int condop = 0;
        if (op & 0x80) { m = prod2(m, bh[CD[ic++] & IDM]); condop = 1; }
        int cnd = condop || depth > 0;
        switch (base) {
        case 0x00: break;
        case 0x01: depth--; break;
        case 0x06: case 0x07: break;
        case 0x10: i1++; break;
        case 0x11: { uint32_t a = Q1[i1++] & IDM; qh[a] = fx(qh[a], m); chk(a, qh[a]); } break;
        case 0x12: { uint32_t a = Q1[i1++] & IDM; qh[a] = fx(qh[a], prod2(m, qh[a])); } break;
        case 0x20: i2++; break;
        case 0x21: { uint32_t a = Q2[0][i2] & IDM, b = Q2[1][i2] & IDM; i2++; qh[b] = fx(qh[b], prod2(m, qh[a])); chk(b, qh[b]); } break;
        case 0x22: { uint32_t a = Q2[0][i2] & IDM, b = Q2[1][i2] & IDM; i2++; F d = prod2(m, fx(qh[a], qh[b])); qh[a] = fx(qh[a], d); qh[b] = fx(qh[b], d); chk(a, qh[a]); chk(b, qh[b]); } break;
        case 0x30: case 0x31: case 0x32: {
            uint32_t a = Q3[0][i3] & IDM, b = Q3[1][i3] & IDM, c = Q3[2][i3] & IDM; i3++;
            if (base == 0x31) {
                F p = prod(qh[a], qh[b]); F d = prod2(m, p);
                if (fz(d)) { fprintf(fo, "%zu\t%zu\tCCX\tdead\t-1\t%d\n", ti, k, cnd); ndead++; }
                else if (feq(p, qh[a]) || feq(p, qh[b]) || feq(p, ONE)) { fprintf(fo, "%zu\t%zu\tCCX\tlinear\t%d\t%d\n", ti, k, feq(p, qh[a]) ? (int)a : feq(p, qh[b]) ? (int)b : -2, cnd); nlin++; }
                else { for (uint32_t q = 0; q < NQ; q++) if (q != c && feq(qh[q], p)) { fprintf(fo, "%zu\t%zu\tCCX\tcopy\t%u\t%d\n", ti, k, q, cnd); ncopy++; break; } }
                qh[c] = fx(qh[c], d); chk(c, qh[c]);
            } else if (base == 0x30) {
                F pab = prod(qh[a], qh[b]), pac = prod(qh[a], qh[c]), pbc = prod(qh[b], qh[c]);
                F d = prod2(m, prod(pab, qh[c]));
                if (fz(d)) { fprintf(fo, "%zu\t%zu\tCCZ\tdead\t-1\t%d\n", ti, k, cnd); ndead++; }
                else if (feq(pab, qh[a]) || feq(pab, qh[b]) || feq(pac, qh[a]) || feq(pac, qh[c]) || feq(pbc, qh[b]) || feq(pbc, qh[c])) { fprintf(fo, "%zu\t%zu\tCCZ\tlinear\t-1\t%d\n", ti, k, cnd); nlin++; }
                else {
                    int found = 0;
                    for (uint32_t q = 0; q < NQ && !found; q++) {
                        if (feq(qh[q], pab)) { fprintf(fo, "%zu\t%zu\tCCZ\tcopy_ab\t%u\t%d\n", ti, k, q, cnd); found = 1; }
                        else if (feq(qh[q], pac)) { fprintf(fo, "%zu\t%zu\tCCZ\tcopy_ac\t%u\t%d\n", ti, k, q, cnd); found = 1; }
                        else if (feq(qh[q], pbc)) { fprintf(fo, "%zu\t%zu\tCCZ\tcopy_bc\t%u\t%d\n", ti, k, q, cnd); found = 1; }
                    }
                    ncopy += found;
                }
            } else {
                F mc = prod2(m, qh[a]); F d = prod2(mc, fx(qh[b], qh[c]));
                if (fz(d)) { fprintf(fo, "%zu\t%zu\tCSWAP\tdead\t-1\t%d\n", ti, k, cnd); ndead++; }
                else if (feq(qh[a], ONE)) { fprintf(fo, "%zu\t%zu\tCSWAP\tlinear\t-1\t%d\n", ti, k, cnd); nlin++; }
                F ob = qh[b], oc = qh[c];
                qh[b] = fx(qh[b], d); qh[c] = fx(qh[c], d); chk(b, qh[b]); chk(c, qh[c]);
                if (!fz(d)) {
                    if (fz(qh[c]) && !fz(oc)) fprintf(fo, "%zu\t%zu\tCSWAP\tuncY\t%u\t%d\n", ti, k, c, cnd);
                    if (fz(qh[b]) && !fz(ob)) fprintf(fo, "%zu\t%zu\tCSWAP\tuncX\t%u\t%d\n", ti, k, b, cnd);
                    if (fz(oc)) fprintf(fo, "%zu\t%zu\tCSWAP\tmoveY\t%u\t%d\n", ti, k, c, cnd);
                    if (fz(ob)) fprintf(fo, "%zu\t%zu\tCSWAP\tmoveX\t%u\t%d\n", ti, k, b, cnd);
                }
            }
            ti++;
        } break;
        case 0x40: { uint32_t b = BT[ib++] & IDM; bh[b] = fx(bh[b], prod2(m, bh[b])); } break;
        case 0x41: { uint32_t b = BT[ib++] & IDM; bh[b] = fx(bh[b], prod2(m, fx(bh[b], ONE))); } break;
        case 0x42: { uint32_t b = BT[ib++] & IDM; bh[b] = fx(bh[b], m); } break;
        case 0x50: { uint32_t a = Q1[i1++] & IDM, b = BT[ib++] & IDM; F r = fresh();
            if (!cnd && !fz(qh[a]) && okh[k]) ht_put(qh[a], k, a);
            bh[b] = fx(bh[b], prod2(m, fx(bh[b], r))); qh[a] = fx(qh[a], prod2(m, qh[a])); } break;
        default: fprintf(stderr, "op %02x\n", op); return 5;
        }
    }
    fclose(fo);
    int nz = 0; for (uint32_t q = 0; q < NQ; q++) nz += !fz(qh[q]);
    printf("monomials %ld; toffoli %zu dead %ld linear %ld copy %ld; nonzero-form qubits at end %d\n", nmon, ti, ndead, nlin, ncopy, nz);
    return 0;
}
