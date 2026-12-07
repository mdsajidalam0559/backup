// prove: exact local exhaustive prover for "CSWAP c x y at op TAU never swaps differing bits"
// (claim F = act * c * (x ^ y) == 0). Backward liveness cone from TAU, cut at a depth-0 op t0 with
// |S(t0)| + fresh HMR outcomes <= K (earliest such cut within L ops), then enumerate all 2^n assignments
// of the cut variables bit-parallel and simulate the window. Proved if F == 0 on every assignment.
// Usage: prove CIRCUIT.kmb K L TAU [TAU ...]
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#define IDM 0x1FFFFFFFu
typedef struct { uint8_t op; uint32_t a, b, c, bit, cond; } Op;  // cond = own condition or UINT32_MAX
static const uint8_t *OPS; static size_t NOPS; static const uint32_t *Q3[3], *Q2[2], *Q1, *BT, *CD;
static uint32_t NQ, NB;
#define CK (1u << 20)
static size_t *ck; // checkpoints: class indices at k*CK: i3,i2,i1,ib,ic
static void idx_at(size_t a, size_t *ix) {
    size_t c = a / CK; memcpy(ix, ck + 5 * c, 5 * sizeof(size_t));
    for (size_t k = c * CK; k < a; k++) { uint8_t o = OPS[k], nq = (o & 0x30) >> 4, b = o & 0x7F;
        if (o == 0x81) { ix[4]++; continue; }
        if (nq == 3) ix[0]++; else if (nq == 2) ix[1]++; else if (nq == 1) ix[2]++;
        if ((b >= 0x40 && b <= 0x42) || b == 0x50) ix[3]++;
        if (o & 0x80) ix[4]++; }
}
static Op *decode(size_t a, size_t b) {
    size_t ix[5]; idx_at(a, ix); Op *w = malloc((b - a) * sizeof(Op));
    for (size_t k = a; k < b; k++) { uint8_t o = OPS[k]; Op *p = &w[k - a]; p->op = o; p->a = p->b = p->c = p->bit = p->cond = UINT32_MAX;
        if (o == 0x81) { p->cond = CD[ix[4]++] & IDM; continue; }
        uint8_t nq = (o & 0x30) >> 4, bs = o & 0x7F;
        if (nq == 3) { p->a = Q3[0][ix[0]] & IDM; p->b = Q3[1][ix[0]] & IDM; p->c = Q3[2][ix[0]] & IDM; ix[0]++; }
        else if (nq == 2) { p->a = Q2[0][ix[1]] & IDM; p->b = Q2[1][ix[1]] & IDM; ix[1]++; }
        else if (nq == 1) { p->a = Q1[ix[2]] & IDM; ix[2]++; }
        if ((bs >= 0x40 && bs <= 0x42) || bs == 0x50) p->bit = BT[ix[3]++] & IDM;
        if (o & 0x80) p->cond = CD[ix[4]++] & IDM; }
    return w;
}
// variable ids: qubit q -> q, bit b -> NQ + b
static uint8_t *live; static uint32_t *livelist; static int nlive;
static void addv(uint32_t v) { if (!live[v]) { live[v] = 1; nlive++; } }
static void delv(uint32_t v) { if (live[v]) { live[v] = 0; nlive--; } }
int main(int argc, char **argv) {
    int fd = open(argv[1], O_RDONLY); struct stat st; fstat(fd, &st);
    const uint8_t *D = mmap(0, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    uint32_t hd[4]; memcpy(hd, D + 16, 16); NQ = hd[1]; NB = hd[2];
    size_t pos = 104;
    while (pos < (size_t)st.st_size) { uint64_t pt, pl; memcpy(&pt, D + pos, 8); memcpy(&pl, D + pos + 8, 8); pos += 16;
        const uint32_t *p = (const uint32_t *)(D + pos);
        switch (pt) { case 1: OPS = D + pos; NOPS = pl; break; case 2: Q3[0] = p; break; case 3: Q3[1] = p; break; case 4: Q3[2] = p; break;
        case 5: Q2[0] = p; break; case 6: Q2[1] = p; break; case 7: Q1 = p; break; case 8: BT = p; break; case 9: CD = p; break; }
        pos += pl; }
    int K = atoi(argv[2]); size_t L = strtoull(argv[3], 0, 10);
    size_t nck = NOPS / CK + 2; ck = calloc(5 * nck, sizeof(size_t));
    { size_t ix[5] = {0}; for (size_t k = 0; k < NOPS; k++) { if (k % CK == 0) memcpy(ck + 5 * (k / CK), ix, sizeof ix);
        uint8_t o = OPS[k], nq = (o & 0x30) >> 4, b = o & 0x7F; if (o == 0x81) { ix[4]++; continue; }
        if (nq == 3) ix[0]++; else if (nq == 2) ix[1]++; else if (nq == 1) ix[2]++;
        if ((b >= 0x40 && b <= 0x42) || b == 0x50) ix[3]++; if (o & 0x80) ix[4]++; } }
    live = calloc(NQ + NB, 1);
    int eqmode = !strcmp(argv[4], "eq"); size_t T1 = 0; uint32_t QA = 0, QB = 0;
    for (int ai = 4; ai < argc; ai++) {
        size_t tau;
        if (eqmode) { if (ai > 4) break; T1 = strtoull(argv[5], 0, 10); QA = atoi(argv[6]); tau = strtoull(argv[7], 0, 10); QB = atoi(argv[8]); }
        else tau = strtoull(argv[ai], 0, 10);
        size_t a = tau > L ? tau - L : 0;
        Op *w = decode(a, tau + 1); size_t n = tau + 1 - a;
        // forward pass: depth and condition stack per op
        int *depth = malloc(n * sizeof(int)); uint32_t **stk = malloc(n * sizeof(uint32_t *));
        uint32_t cur[512]; int d = 0; int bad = 0;
        for (size_t i = 0; i < n; i++) { depth[i] = d; stk[i] = malloc((d + 1) * 4); memcpy(stk[i], cur, d * 4);
            if (w[i].op == 0x81) { cur[d++] = w[i].cond; } else if ((w[i].op & 0x7F) == 0x01) { if (d > 0) d--; else bad = 1; } }
        Op *T = &w[n - 1];
        if (!eqmode && (T->op & 0x7F) != 0x32) { printf("%zu notcswap\n", tau); continue; }
        size_t t1i = T1 - a;
        memset(live, 0, NQ + NB); nlive = 0;
        if (eqmode) addv(QB); else { addv(T->a); addv(T->b); addv(T->c);
        if (T->cond != UINT32_MAX) addv(NQ + T->cond);
        for (int j = 0; j < depth[n - 1]; j++) addv(NQ + stk[n - 1][j]); }
        int nfresh = 0; size_t cut = SIZE_MAX; int cutn = 0;
        // track which HMR bits are fresh vars: mark op index
        uint8_t *freshop = calloc(n, 1);
        for (size_t ii = n - 1; ii-- > 0;) {
            Op *p = &w[ii]; uint8_t o = p->op, bs = o & 0x7F;
            int condd = (o & 0x80) || depth[ii] > 0;
            #define ADDCONDS do { if (o & 0x80) addv(NQ + p->cond); for (int j = 0; j < depth[ii]; j++) addv(NQ + stk[ii][j]); } while (0)
            if (o == 0x81 || bs == 0x01 || bs == 0x00 || bs == 0x06 || bs == 0x07 || bs == 0x10 || bs == 0x20 || bs == 0x30) {}
            else if (bs == 0x11) { if (live[p->a]) ADDCONDS; }
            else if (bs == 0x12) { if (live[p->a]) { if (!condd) delv(p->a); else ADDCONDS; } }
            else if (bs == 0x21) { if (live[p->b]) { addv(p->a); ADDCONDS; } }
            else if (bs == 0x22) { if (live[p->a] || live[p->b]) { addv(p->a); addv(p->b); ADDCONDS; } }
            else if (bs == 0x31) { if (live[p->c]) { addv(p->a); addv(p->b); ADDCONDS; } }
            else if (bs == 0x32) { if (live[p->b] || live[p->c]) { addv(p->a); addv(p->b); addv(p->c); ADDCONDS; } }
            else if (bs == 0x40 || bs == 0x41) { if (live[NQ + p->bit]) { if (!condd) delv(NQ + p->bit); else ADDCONDS; } }
            else if (bs == 0x42) { if (live[NQ + p->bit]) ADDCONDS; }
            else if (bs == 0x50) { int lb = live[NQ + p->bit], lq = live[p->a];
                if (lb) { if (!condd) { delv(NQ + p->bit); nfresh++; freshop[ii] = 1; } else { ADDCONDS; freshop[ii] = 1; nfresh++; } }
                if (lq) { if (!condd) delv(p->a); else ADDCONDS; } }
            if (eqmode && ii == t1i) addv(QA);
            if (depth[ii] == 0 && o != 0x81 && nlive + nfresh <= K && (!eqmode || ii < t1i)) { cut = ii; cutn = nlive + nfresh; }
        }
        if (cut == SIZE_MAX || bad) { printf("%zu nocut\n", tau); fflush(stdout); goto next; }
        {
            // recompute live set at the cut: redo backward pass down to cut
            memset(live, 0, NQ + NB); nlive = 0; nfresh = 0; memset(freshop, 0, n);
            if (eqmode) addv(QB); else { addv(T->a); addv(T->b); addv(T->c);
            if (T->cond != UINT32_MAX) addv(NQ + T->cond);
            for (int j = 0; j < depth[n - 1]; j++) addv(NQ + stk[n - 1][j]); }
            for (size_t ii = n - 1; ii-- > cut;) {
                Op *p = &w[ii]; uint8_t o = p->op, bs = o & 0x7F; int condd = (o & 0x80) || depth[ii] > 0;
                if (o == 0x81 || bs == 0x01 || bs == 0x00 || bs == 0x06 || bs == 0x07 || bs == 0x10 || bs == 0x20 || bs == 0x30) {}
                else if (bs == 0x11) { if (live[p->a]) ADDCONDS; }
                else if (bs == 0x12) { if (live[p->a]) { if (!condd) delv(p->a); else ADDCONDS; } }
                else if (bs == 0x21) { if (live[p->b]) { addv(p->a); ADDCONDS; } }
                else if (bs == 0x22) { if (live[p->a] || live[p->b]) { addv(p->a); addv(p->b); ADDCONDS; } }
                else if (bs == 0x31) { if (live[p->c]) { addv(p->a); addv(p->b); ADDCONDS; } }
                else if (bs == 0x32) { if (live[p->b] || live[p->c]) { addv(p->a); addv(p->b); addv(p->c); ADDCONDS; } }
                else if (bs == 0x40 || bs == 0x41) { if (live[NQ + p->bit]) { if (!condd) delv(NQ + p->bit); else ADDCONDS; } }
                else if (bs == 0x42) { if (live[NQ + p->bit]) ADDCONDS; }
                else if (bs == 0x50) { int lb = live[NQ + p->bit], lq = live[p->a];
                    if (lb) { if (!condd) delv(NQ + p->bit); else ADDCONDS; freshop[ii] = 1; nfresh++; }
                    if (lq) { if (!condd) delv(p->a); else ADDCONDS; } }
                if (eqmode && ii == t1i) addv(QA);
            }
            // variables: live at cut (state before op cut+1... we cut AFTER op `cut`, i.e. simulate ops cut+1..tau)
            int nv = 0; uint32_t *vars = malloc((NQ + NB) * 4);
            for (uint32_t v = 0; v < NQ + NB; v++) if (live[v]) vars[nv++] = v;
            int ntot = nv + nfresh;
            if (ntot > K) { printf("%zu cutmismatch %d\n", tau, ntot); goto next; }
            int nw = ntot > 6 ? 1 << (ntot - 6) : 1; // words
            static int32_t *cmap = 0; if (!cmap) cmap = malloc((NQ + NB) * 4);
            for (uint32_t v = 0; v < NQ + NB; v++) cmap[v] = -1;
            int nc = 0;
            #define MAPV(v) do { if ((v) != UINT32_MAX && cmap[v] < 0) cmap[v] = nc++; } while (0)
            for (int j = 0; j < nv; j++) MAPV(vars[j]);
            if (eqmode) { MAPV(QA); MAPV(QB); }
            for (size_t ii = cut + 1; ii < n; ii++) { Op *p = &w[ii]; MAPV(p->a); MAPV(p->b); MAPV(p->c);
                if (p->bit != UINT32_MAX) MAPV(NQ + p->bit); if (p->cond != UINT32_MAX) MAPV(NQ + p->cond); }
            uint64_t *Qs = calloc((size_t)nc * nw, 8);
            #define QV(v) (Qs + (size_t)cmap[v] * nw)
            // assign variables: var j <- bit j of assignment index s = word*64 + lane
            for (int j = 0; j < nv; j++) { uint64_t *row = QV(vars[j]);
                for (int wd = 0; wd < nw; wd++) { uint64_t v = 0; for (int l = 0; l < 64; l++) { uint64_t s = (uint64_t)wd * 64 + l; if (s >> j & 1) v |= 1ull << l; } row[wd] = v; } }
            int fj = nv; uint64_t act[512 * 0 + 1]; (void)act;
            uint64_t *stack = malloc((size_t)520 * nw * 8), *tmp = malloc(nw * 8);
            // initial condition stack at cut+1 is depth 0
            uint64_t *curm = stack; for (int wd = 0; wd < nw; wd++) curm[wd] = ~0ull; int dd = 0;
            uint64_t viol = 0; uint64_t *snap = eqmode ? malloc(nw * 8) : 0;
            for (size_t ii = cut + 1; ii < n; ii++) {
                Op *p = &w[ii]; uint8_t o = p->op, bs = o & 0x7F;
                if (eqmode && ii == t1i) memcpy(snap, QV(QA), nw * 8);
                if (eqmode && ii == n - 1) { uint64_t *bb_ = QV(QB); for (int wd = 0; wd < nw; wd++) viol |= snap[wd] ^ bb_[wd]; break; }
                if (o == 0x81) { uint64_t *cb = QV(NQ + p->cond), *nx = stack + (size_t)(dd + 1) * nw;
                    for (int wd = 0; wd < nw; wd++) nx[wd] = curm[wd] & cb[wd]; dd++; curm = nx; continue; }
                if (bs == 0x01) { dd--; curm = stack + (size_t)dd * nw; continue; }
                const uint64_t *m = curm;
                if (o & 0x80) { uint64_t *cb = QV(NQ + p->cond); for (int wd = 0; wd < nw; wd++) tmp[wd] = curm[wd] & cb[wd]; m = tmp; }
                uint64_t *A = p->a != UINT32_MAX ? QV(p->a) : 0, *B = p->b != UINT32_MAX ? QV(p->b) : 0, *C = p->c != UINT32_MAX ? QV(p->c) : 0;
                uint64_t *BB = p->bit != UINT32_MAX ? QV(NQ + p->bit) : 0;
                if (ii == n - 1) { for (int wd = 0; wd < nw; wd++) viol |= m[wd] & A[wd] & (B[wd] ^ C[wd]); break; }
                switch (bs) {
                case 0x11: for (int wd = 0; wd < nw; wd++) A[wd] ^= m[wd]; break;
                case 0x12: for (int wd = 0; wd < nw; wd++) A[wd] &= ~m[wd]; break;
                case 0x21: for (int wd = 0; wd < nw; wd++) B[wd] ^= A[wd] & m[wd]; break;
                case 0x22: for (int wd = 0; wd < nw; wd++) { uint64_t t = (A[wd] ^ B[wd]) & m[wd]; A[wd] ^= t; B[wd] ^= t; } break;
                case 0x31: for (int wd = 0; wd < nw; wd++) C[wd] ^= A[wd] & B[wd] & m[wd]; break;
                case 0x32: for (int wd = 0; wd < nw; wd++) { uint64_t t = (B[wd] ^ C[wd]) & A[wd] & m[wd]; B[wd] ^= t; C[wd] ^= t; } break;
                case 0x40: for (int wd = 0; wd < nw; wd++) BB[wd] &= ~m[wd]; break;
                case 0x41: for (int wd = 0; wd < nw; wd++) BB[wd] |= m[wd]; break;
                case 0x42: for (int wd = 0; wd < nw; wd++) BB[wd] ^= m[wd]; break;
                case 0x50: {
                    uint64_t *R = 0;
                    if (freshop[ii]) { R = malloc(nw * 8); for (int wd = 0; wd < nw; wd++) { uint64_t v = 0; for (int l = 0; l < 64; l++) { uint64_t s = (uint64_t)wd * 64 + l; if (s >> fj & 1) v |= 1ull << l; } R[wd] = v; } fj++; }
                    for (int wd = 0; wd < nw; wd++) { uint64_t r = R ? R[wd] : 0; BB[wd] = (BB[wd] & ~m[wd]) | (r & m[wd]); A[wd] &= ~m[wd]; }
                    free(R); } break;
                default: break;
                }
            }
            printf("%zu %s nc=%d n=%d (vars %d fresh %d) cut=%zu window=%zu\n", tau, viol ? "FALSE" : "PROVED", nc, ntot, nv, nfresh, a + cut, n - 1 - cut);
            fflush(stdout);
            free(Qs); free(vars); free(stack); free(tmp);
        }
    next:
        for (size_t i = 0; i < n; i++) free(stk[i]);
        free(stk); free(depth); free(w); free(freshop);
    }
    return 0;
}
