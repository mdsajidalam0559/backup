// kmbhold: "livescan" product holding. GVN (2-D-span canonical 128-bit forms, as kmbsym) over the whole circuit;
// collects unconditioned depth-0 CCX with their product forms and the exact idle-zero intervals of every qubit
// (wire untouched between two events and GVN form 0 after the first). Pairs consecutive CCX with equal product
// forms; greedily (shortest span first) assigns an idle-zero wire s spanning [o1, o2]; each CCX in at most one pair.
// Output TSV: o1 a1 b1 t1 o2 a2 b2 t2 s
// Usage: kmbhold CIRCUIT.kmb OUT.tsv [maxspan]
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
    if (fz(x) || fz(y)) return z; if (feq(x, ONE)) return y; if (feq(y, ONE)) return x; if (feq(x, y)) return x;
    if (feq(fx(x, y), ONE)) return z;
    if (lt(y, x)) { F t = x; x = y; y = t; }
    F r = {sm(x.a ^ sm(y.a ^ 0xABCDEF) ^ sm(x.b + 3)), sm(y.b ^ sm(x.a + 0x55) ^ sm(y.a ^ 0x31337))}; return r;
}
typedef struct { F p; uint64_t k; uint32_t a, b, t; int used; } C;
typedef struct { uint64_t s, e; } IV;
typedef struct { IV *v; size_t n, cap; } IVV;
static void ivpush(IVV *x, uint64_t s, uint64_t e) { if (x->n == x->cap) { x->cap = x->cap ? 2 * x->cap : 64; x->v = realloc(x->v, x->cap * sizeof(IV)); } x->v[x->n].s = s; x->v[x->n].e = e; x->n++; }
typedef struct { size_t i, j; uint64_t span; } P;
static int cmpP(const void *x, const void *y) { const P *a = x, *b = y; return a->span < b->span ? -1 : a->span > b->span; }
static C *cc; static int cmpC(const void *x, const void *y) { const C *a = &cc[*(const size_t *)x], *b = &cc[*(const size_t *)y];
    if (a->p.a != b->p.a) return a->p.a < b->p.a ? -1 : 1; if (a->p.b != b->p.b) return a->p.b < b->p.b ? -1 : 1; return a->k < b->k ? -1 : a->k > b->k; }
int main(int argc, char **argv) {
    int fd = open(argv[1], O_RDONLY); struct stat st; fstat(fd, &st);
    const uint8_t *D = mmap(0, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    uint32_t hd[4]; memcpy(hd, D + 16, 16); uint32_t NQ = hd[1], NB = hd[2];
    uint64_t maxspan = argc > 3 ? strtoull(argv[3], 0, 10) : (uint64_t)-1;
    const uint8_t *OPS = 0; size_t NOPS = 0; const uint32_t *Q3[3], *Q2[2], *Q1 = 0, *BT = 0, *CD = 0;
    F *qh = calloc(NQ, sizeof(F)), *bh = calloc(NB, sizeof(F)); ONE = fresh();
    size_t pos = 104;
    while (pos < (size_t)st.st_size) { uint64_t pt, pl; memcpy(&pt, D + pos, 8); memcpy(&pl, D + pos + 8, 8); pos += 16;
        const uint8_t *p = D + pos;
        switch (pt) {
        case 0: { uint32_t nl, rl; memcpy(&nl, p, 4); memcpy(&rl, p + 4, 4);
            for (uint32_t i = 0; i < rl; i++) { uint32_t id; memcpy(&id, p + 8 + nl + 4 * i, 4); if (id >> 31) qh[id & IDM] = fresh(); else bh[id & IDM] = fresh(); } } break;
        case 1: OPS = p; NOPS = pl; break; case 2: Q3[0] = (const uint32_t *)p; break; case 3: Q3[1] = (const uint32_t *)p; break; case 4: Q3[2] = (const uint32_t *)p; break;
        case 5: Q2[0] = (const uint32_t *)p; break; case 6: Q2[1] = (const uint32_t *)p; break; case 7: Q1 = (const uint32_t *)p; break; case 8: BT = (const uint32_t *)p; break; case 9: CD = (const uint32_t *)p; break; }
        pos += pl; }
    IVV *iv = calloc(NQ, sizeof(IVV)); uint64_t *last = malloc(NQ * 8); uint8_t *zero = malloc(NQ);
    for (uint32_t q = 0; q < NQ; q++) { last[q] = (uint64_t)-1; zero[q] = fz(qh[q]); }
    size_t ncap = 1 << 20, nc = 0; cc = malloc(ncap * sizeof(C));
    F stk[1024]; int depth = 0; stk[0] = ONE;
    size_t i3 = 0, i2 = 0, i1 = 0, ib = 0, ic = 0;
#define TOUCH(q) do { uint32_t _q = (q); if (zero[_q]) ivpush(&iv[_q], last[_q], k); last[_q] = k; } while (0)
#define AFTER(q) do { uint32_t _q = (q); zero[_q] = fz(qh[_q]); } while (0)
    for (size_t k = 0; k < NOPS; k++) {
        uint8_t op = OPS[k];
        if (op == 0x81) { F c = bh[CD[ic++] & IDM]; stk[depth + 1] = prod(stk[depth], c); depth++; continue; }
        uint8_t base = op & 0x7F; F m = stk[depth]; int condop = 0;
        if (op & 0x80) { m = prod(m, bh[CD[ic++] & IDM]); condop = 1; }
        int cnd = condop || depth > 0;
        switch (base) {
        case 0x00: case 0x06: case 0x07: break;
        case 0x01: depth--; break;
        case 0x10: { uint32_t a = Q1[i1++] & IDM; TOUCH(a); } break;
        case 0x11: { uint32_t a = Q1[i1++] & IDM; TOUCH(a); qh[a] = fx(qh[a], m); AFTER(a); } break;
        case 0x12: { uint32_t a = Q1[i1++] & IDM; TOUCH(a); qh[a] = fx(qh[a], prod(m, qh[a])); AFTER(a); } break;
        case 0x20: { uint32_t a = Q2[0][i2] & IDM, b = Q2[1][i2] & IDM; i2++; TOUCH(a); TOUCH(b); } break;
        case 0x21: { uint32_t a = Q2[0][i2] & IDM, b = Q2[1][i2] & IDM; i2++; TOUCH(a); TOUCH(b); qh[b] = fx(qh[b], prod(m, qh[a])); AFTER(b); } break;
        case 0x22: { uint32_t a = Q2[0][i2] & IDM, b = Q2[1][i2] & IDM; i2++; TOUCH(a); TOUCH(b); F d = prod(m, fx(qh[a], qh[b])); qh[a] = fx(qh[a], d); qh[b] = fx(qh[b], d); AFTER(a); AFTER(b); } break;
        case 0x30: { uint32_t a = Q3[0][i3] & IDM, b = Q3[1][i3] & IDM, c = Q3[2][i3] & IDM; i3++; TOUCH(a); TOUCH(b); TOUCH(c); } break;
        case 0x31: { uint32_t a = Q3[0][i3] & IDM, b = Q3[1][i3] & IDM, c = Q3[2][i3] & IDM; i3++; TOUCH(a); TOUCH(b); TOUCH(c);
            F p = prod(qh[a], qh[b]);
            if (!cnd && !fz(p) && !feq(p, qh[a]) && !feq(p, qh[b]) && !feq(p, ONE)) {
                if (nc == ncap) { ncap *= 2; cc = realloc(cc, ncap * sizeof(C)); }
                cc[nc].p = p; cc[nc].k = k; cc[nc].a = a; cc[nc].b = b; cc[nc].t = c; cc[nc].used = 0; nc++; }
            qh[c] = fx(qh[c], prod(m, p)); AFTER(c); } break;
        case 0x32: { uint32_t a = Q3[0][i3] & IDM, b = Q3[1][i3] & IDM, c = Q3[2][i3] & IDM; i3++; TOUCH(a); TOUCH(b); TOUCH(c);
            F d = prod(prod(m, qh[a]), fx(qh[b], qh[c])); qh[b] = fx(qh[b], d); qh[c] = fx(qh[c], d); AFTER(b); AFTER(c); } break;
        case 0x40: { uint32_t b = BT[ib++] & IDM; bh[b] = fx(bh[b], prod(m, bh[b])); } break;
        case 0x41: { uint32_t b = BT[ib++] & IDM; bh[b] = fx(bh[b], prod(m, fx(bh[b], ONE))); } break;
        case 0x42: { uint32_t b = BT[ib++] & IDM; bh[b] = fx(bh[b], m); } break;
        case 0x50: { uint32_t a = Q1[i1++] & IDM, b = BT[ib++] & IDM; F r = fresh(); TOUCH(a);
            bh[b] = fx(bh[b], prod(m, fx(bh[b], r))); qh[a] = fx(qh[a], prod(m, qh[a])); AFTER(a); } break;
        default: fprintf(stderr, "op %02x\n", op); return 5;
        }
    }
    for (uint32_t q = 0; q < NQ; q++) if (zero[q]) ivpush(&iv[q], last[q], NOPS);
    size_t niv = 0; for (uint32_t q = 0; q < NQ; q++) niv += iv[q].n;
    fprintf(stderr, "ccx %zu, zero intervals %zu\n", nc, niv);
    // pairs of consecutive equal products
    size_t *ord = malloc(nc * sizeof(size_t)); for (size_t i = 0; i < nc; i++) ord[i] = i;
    qsort(ord, nc, sizeof(size_t), cmpC);
    P *pr = malloc(nc * sizeof(P)); size_t np = 0;
    for (size_t i = 0; i + 1 < nc; i++) { C *x = &cc[ord[i]], *y = &cc[ord[i + 1]];
        if (feq(x->p, y->p) && y->k - x->k <= maxspan) { pr[np].i = ord[i]; pr[np].j = ord[i + 1]; pr[np].span = y->k - x->k; np++; } }
    qsort(pr, np, sizeof(P), cmpP);
    fprintf(stderr, "equal-product pairs %zu\n", np); { FILE *pp = fopen("pairs.txt", "w"); for (size_t i = 0; i < np; i++) fprintf(pp, "%llu %llu\n", (unsigned long long)cc[pr[i].i].k, (unsigned long long)cc[pr[i].j].k); fclose(pp); }
    { int32_t *cov = calloc(NOPS + 2, 4);
      for (uint32_t q = 0; q < NQ; q++) for (size_t j = 0; j < iv[q].n; j++) { uint64_t s0 = iv[q].v[j].s == (uint64_t)-1 ? 0 : iv[q].v[j].s + 1; uint64_t e0 = iv[q].v[j].e; if (e0 > s0) { cov[s0]++; cov[e0]--; } }
      for (size_t k = 1; k <= NOPS; k++) cov[k] += cov[k - 1];
      long h[12] = {0}; for (size_t k = 0; k < NOPS; k++) { int c = cov[k]; h[c > 10 ? 11 : c]++; }
      fprintf(stderr, "free-wire histogram over ops (0..10, >10):"); for (int i = 0; i < 12; i++) fprintf(stderr, " %ld", h[i]); fprintf(stderr, "\n");
      long z = 0; for (size_t pi = 0; pi < np; pi++) { int mn = 1 << 30; for (uint64_t k = cc[pr[pi].i].k; k <= cc[pr[pi].j].k; k++) if (cov[k] < mn) mn = cov[k]; if (mn > 0) z++; }
      fprintf(stderr, "pairs whose span always has >=1 free wire: %ld of %zu\n", z, np); free(cov); }
    // roving holds: flatten intervals, sort by start, chain by furthest end
    typedef struct { uint64_t s, e; uint32_t q; } FI;
    FI *fi = malloc(niv * sizeof(FI)); size_t nf = 0;
    for (uint32_t q = 0; q < NQ; q++) for (size_t j = 0; j < iv[q].n; j++) { fi[nf].s = iv[q].v[j].s == (uint64_t)-1 ? 0 : iv[q].v[j].s + 1; fi[nf].e = iv[q].v[j].e; fi[nf].q = q; nf++; }
    // fi.s = first op index after the last touch (wire idle from s .. e-1, touched at e)
    int cmpFI(const void *x, const void *y) { const FI *p = x, *r = y; return p->s < r->s ? -1 : p->s > r->s; }
    qsort(fi, nf, sizeof(FI), cmpFI);
    IVV *usedv = calloc(nf, sizeof(IVV));  // used sub-ranges per interval
    FILE *fo = fopen(argv[2], "w"); size_t nas = 0, nhops = 0;
    size_t *chain = malloc(1000000 * sizeof(size_t)); uint64_t *cin = malloc(1000000 * 8);
    for (size_t pi = 0; pi < np; pi++) {
        C *x = &cc[pr[pi].i], *y = &cc[pr[pi].j];
        if (x->used || y->used) continue;
        uint64_t o1 = x->k, o2 = y->k, c = o1; size_t nchn = 0; int ok = 1;
        while (1) {
            // candidates: intervals with s <= c (idle at op c means s <= c and e > c), unused over [c, min(e, o2)]
            size_t lo = 0, hi = nf; while (lo < hi) { size_t mid = (lo + hi) / 2; if (fi[mid].s <= c) lo = mid + 1; else hi = mid; }
            size_t best = (size_t)-1; uint64_t be = c;
            for (size_t j = lo; j-- > 0;) {
                if (fi[j].e <= be) continue;
                uint64_t to = fi[j].e < o2 + 1 ? fi[j].e : o2 + 1; int free_ = 1;
                for (size_t u = 0; u < usedv[j].n && free_; u++) if (!(usedv[j].v[u].e < c || usedv[j].v[u].s > to)) free_ = 0;
                if (!free_) continue;
                best = j; be = fi[j].e;
                if (be > o2) break;
                if (lo - j > 4000) break;  // bounded scan
            }
            if (best == (size_t)-1) { ok = 0; break; }
            if (nchn >= 1000000) { ok = 0; break; }
            chain[nchn] = best; cin[nchn] = c; nchn++;
            if (fi[best].e > o2) break;
            c = fi[best].e;  // hop just before op c
        }
        if (!ok) continue;
        for (size_t h = 0; h < nchn; h++) { uint64_t to = h + 1 < nchn ? cin[h + 1] : o2 + 1; ivpush(&usedv[chain[h]], cin[h], to); }
        x->used = y->used = 1; nas++; nhops += nchn - 1;
        fprintf(fo, "%llu\t%u\t%u\t%u\t%llu\t%u\t%u\t%u\t%zu", (unsigned long long)o1, x->a, x->b, x->t, (unsigned long long)o2, y->a, y->b, y->t, nchn);
        for (size_t h = 0; h < nchn; h++) fprintf(fo, "\t%llu:%u", (unsigned long long)cin[h], fi[chain[h]].q);
        fprintf(fo, "\n");
    }
    fclose(fo);
    printf("assigned pairs %zu (hops %zu)\n", nas, nhops);
    return 0;
}
