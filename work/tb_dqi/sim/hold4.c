// hold4: pair equal products (exact ANF hashes from anf.cpp) and assign roving idle-zero scratch chains.
// Hops (SWAP old new) are placed at depth 0: right before op c if c is at depth 0, else before the enclosing
// top-level PUSH (which must lie inside both the old and new idle intervals).
// Usage: hold4 CIRCUIT.kmb PREFIX OUT.tsv [maxhops]
// OUT line: o1 a1 b1 t1 o2 a2 b2 t2 nhops w0 [hop_pos:w ...]
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
typedef struct __attribute__((packed)) { uint64_t k; uint32_t a, b, t; uint64_t h0, h1; uint8_t fl; } CC;
typedef struct { uint64_t s, e; uint32_t q; } FI;
typedef struct { uint64_t s, e; } SEG;
typedef struct { SEG *v; size_t n, cap; } SV;
static void svpush(SV *x, uint64_t s, uint64_t e) { if (x->n == x->cap) { x->cap = x->cap ? 2 * x->cap : 4; x->v = realloc(x->v, x->cap * sizeof(SEG)); } x->v[x->n].s = s; x->v[x->n].e = e; x->n++; }
static CC *cc;
static int cmpH(const void *x, const void *y) { const CC *a = &cc[*(const size_t *)x], *b = &cc[*(const size_t *)y];
    if (a->h0 != b->h0) return a->h0 < b->h0 ? -1 : 1; if (a->h1 != b->h1) return a->h1 < b->h1 ? -1 : 1; return a->k < b->k ? -1 : a->k > b->k; }
typedef struct { size_t i, j; uint64_t span; } P;
static int cmpP(const void *x, const void *y) { const P *a = x, *b = y; return a->span < b->span ? -1 : a->span > b->span; }
static int cmpFI(const void *x, const void *y) { const FI *p = x, *r = y; return p->s < r->s ? -1 : p->s > r->s; }
static int16_t *dep;
static uint64_t hop_pos(uint64_t c) { uint64_t p = c; while (p > 0 && dep[p] > 0) p--; return p; }  // dep[p] = depth before op p
int main(int argc, char **argv) {
    int fd = open(argv[1], O_RDONLY); struct stat st; fstat(fd, &st);
    const uint8_t *D = mmap(0, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    const uint8_t *OPS = 0; size_t NOPS = 0; size_t pos = 104;
    while (pos < (size_t)st.st_size) { uint64_t pt, pl; memcpy(&pt, D + pos, 8); memcpy(&pl, D + pos + 8, 8); pos += 16; if (pt == 1) { OPS = D + pos; NOPS = pl; } pos += pl; }
    dep = malloc((NOPS + 1) * 2); int d = 0; for (size_t k = 0; k < NOPS; k++) { dep[k] = d; if (OPS[k] == 0x81) d++; else if ((OPS[k] & 0x7F) == 0x01) d--; } dep[NOPS] = 0;
    char path[4096]; size_t maxhops = argc > 4 ? strtoull(argv[4], 0, 10) : 100000;
    snprintf(path, sizeof path, "%s.ccx", argv[2]); FILE *f = fopen(path, "rb"); fseek(f, 0, SEEK_END); size_t nc = ftell(f) / sizeof(CC); fseek(f, 0, SEEK_SET);
    cc = malloc(nc * sizeof(CC)); if (fread(cc, sizeof(CC), nc, f) != nc) return 3; fclose(f);
    snprintf(path, sizeof path, "%s.iv", argv[2]); f = fopen(path, "rb"); fseek(f, 0, SEEK_END); size_t nf = ftell(f) / 20; fseek(f, 0, SEEK_SET);
    FI *fi = malloc(nf * sizeof(FI)); for (size_t i = 0; i < nf; i++) { uint32_t q; uint64_t s, e; if (fread(&q, 4, 1, f) != 1 || fread(&s, 8, 1, f) != 1 || fread(&e, 8, 1, f) != 1) return 3; fi[i].q = q; fi[i].s = s; fi[i].e = e; } fclose(f);
    qsort(fi, nf, sizeof(FI), cmpFI);
    fprintf(stderr, "ccx %zu intervals %zu\n", nc, nf);
    size_t *ord = malloc(nc * sizeof(size_t)); for (size_t i = 0; i < nc; i++) ord[i] = i; qsort(ord, nc, sizeof(size_t), cmpH);
    P *pr = malloc(nc * sizeof(P)); size_t np = 0;
    for (size_t i = 0; i + 1 < nc; i++) { CC *x = &cc[ord[i]], *y = &cc[ord[i + 1]];
        if (x->h0 == y->h0 && x->h1 == y->h1 && !x->fl && !y->fl && (x->h0 | x->h1)) { pr[np].i = ord[i]; pr[np].j = ord[i + 1]; pr[np].span = y->k - x->k; np++; } }
    qsort(pr, np, sizeof(P), cmpP);
    fprintf(stderr, "equal-product pairs %zu\n", np);
    uint8_t *used = calloc(nc, 1); SV *uv = calloc(nf, sizeof(SV));
    size_t *chain = malloc(200000 * sizeof(size_t)); uint64_t *cin = malloc(200000 * 8);
    FILE *fo = fopen(argv[3], "w"); size_t nas = 0, nh = 0;
    for (size_t pi = 0; pi < np; pi++) {
        size_t I = pr[pi].i, J = pr[pi].j; if (used[I] || used[J]) continue;
        uint64_t o1 = cc[I].k, o2 = cc[J].k, c = o1; size_t n = 0; int ok = 1;
        // first interval must be idle across op o1 (s <= o1 < e); hop k: old wire touched at op c -> new wire idle
        // over [hp, c] where hp = hop_pos(c) (depth-0 insertion point), and old wire idle until c
        uint64_t need_from = o1;
        while (1) {
            uint64_t at = need_from;   // new interval must satisfy s <= at and e > c(=at for first) and be free
            size_t lo = 0, hi = nf; while (lo < hi) { size_t mid = (lo + hi) / 2; if (fi[mid].s <= at) lo = mid + 1; else hi = mid; }
            size_t best = (size_t)-1; uint64_t be = c;
            size_t scanned = 0;
            for (size_t j = lo; j-- > 0 && scanned < 6000; scanned++) {
                if (fi[j].e <= be) continue;
                uint64_t to = fi[j].e < o2 + 1 ? fi[j].e : o2 + 1; int fr = 1;
                for (size_t u = 0; u < uv[j].n && fr; u++) if (!(uv[j].v[u].e < at || uv[j].v[u].s > to)) fr = 0;
                if (!fr) continue;
                if (n > 0 && fi[j].q == fi[chain[n - 1]].q) continue;
                best = j; be = fi[j].e; if (be > o2) break;
            }
            if (best == (size_t)-1 || n >= maxhops + 1) { ok = 0; break; }
            chain[n] = best; cin[n] = at; n++;
            if (fi[best].e > o2) break;
            c = fi[best].e;                 // old wire touched at op c
            uint64_t hp = hop_pos(c);        // insert SWAP before op hp (depth 0)
            if (hp < at + 1) { ok = 0; break; }
            need_from = hp;                  // new wire must be idle from hp (s <= hp) past c
            c = c;                           // new interval needs e > c
            be = c;
        }
        if (!ok) continue;
        for (size_t h = 0; h < n; h++) { uint64_t to = h + 1 < n ? fi[chain[h]].e : o2 + 1; svpush(&uv[chain[h]], cin[h], to); }
        used[I] = used[J] = 1; nas++; nh += n - 1;
        fprintf(fo, "%llu\t%u\t%u\t%u\t%llu\t%u\t%u\t%u\t%zu\t%u", (unsigned long long)o1, cc[I].a, cc[I].b, cc[I].t, (unsigned long long)o2, cc[J].a, cc[J].b, cc[J].t, n - 1, fi[chain[0]].q);
        for (size_t h = 1; h < n; h++) fprintf(fo, "\t%llu:%u", (unsigned long long)cin[h], fi[chain[h]].q);
        fprintf(fo, "\n");
    }
    fclose(fo);
    printf("assigned %zu pairs, %zu hops\n", nas, nh);
    return 0;
}
