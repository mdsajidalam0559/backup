// mc3: is a 6-variable phase function f realizable with 3 Toffolis (AND a1, AND a2, then one CCZ / AND a3),
// i.e. f in span{quadratics over (x, a1, a2)} + P*L7 with P = L5*L6?  Exhaustive over subspaces.
// Usage: mc3 TT(64 chars, bit x = f(x)) [threads]
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef uint64_t u64;
static u64 F, X[6];
static int NA1; static int A1u[700], A1v[700];
static volatile int found = 0;
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static int NTH;

typedef struct { u64 piv[64]; int np; u64 tab[8][256]; } Proj;
static u64 reduce_basis(u64 *piv, int np, u64 v) { for (int i = 0; i < np; i++) { u64 p = piv[i]; u64 hb = p & -p; if (v & hb) v ^= p; } return v; }
// build echelon with pivot = lowest set bit, fully reduced
static int add_vec(u64 *piv, int np, u64 v) {
    v = reduce_basis(piv, np, v);
    if (!v) return np;
    u64 hb = v & -v;
    for (int i = 0; i < np; i++) if (piv[i] & hb) piv[i] ^= v;
    piv[np] = v; return np + 1;
}
static void build_proj(Proj *P, u64 *vecs, int n) {
    P->np = 0; for (int i = 0; i < n; i++) P->np = add_vec(P->piv, P->np, vecs[i]);
    for (int j = 0; j < 8; j++) for (int b = 0; b < 256; b++) P->tab[j][b] = reduce_basis(P->piv, P->np, (u64)b << (8 * j));
}
static inline u64 proj(const Proj *P, u64 v) { u64 r = 0; for (int j = 0; j < 8; j++) r ^= P->tab[j][(v >> (8 * j)) & 255]; return r; }
static u64 lin6(int m) { u64 r = 0; for (int i = 0; i < 6; i++) if (m >> i & 1) r ^= X[i]; return r; }
static int in_span(u64 *v, int n, u64 t) {
    u64 piv[16]; int np = 0;
    for (int i = 0; i < n; i++) np = add_vec(piv, np, v[i]);
    return reduce_basis(piv, np, t) == 0;
}
static void *work(void *arg) {
    long tid = (long)arg;
    Proj *P = malloc(sizeof(Proj));
    for (int ia = tid; ia < NA1 && !found; ia += NTH) {
        u64 a1 = lin6(A1u[ia]) & lin6(A1v[ia]);
        u64 w7[7]; for (int i = 0; i < 6; i++) w7[i] = X[i]; w7[6] = a1;
        for (int m1 = 1; m1 < 128 && !found; m1++) for (int m2 = m1 + 1; m2 < 128; m2++) {
            int m3 = m1 ^ m2; if (m3 < m2) continue;   // canonical: m1 < m2 < m1^m2
            u64 L3 = 0, L4 = 0; for (int i = 0; i < 7; i++) { if (m1 >> i & 1) L3 ^= w7[i]; if (m2 >> i & 1) L4 ^= w7[i]; }
            u64 a2 = L3 & L4;
            u64 w9[9]; w9[0] = ~0ull; for (int i = 0; i < 6; i++) w9[1 + i] = X[i]; w9[7] = a1; w9[8] = a2;
            u64 vecs[64]; int n = 0;
            for (int i = 0; i < 9; i++) for (int j = i; j < 9; j++) vecs[n++] = w9[i] & w9[j];
            build_proj(P, vecs, n);
            u64 fr = proj(P, F);
            if (!fr) { pthread_mutex_lock(&mu); printf("FOUND2 a1=(%d,%d) a2=(%d,%d)\n", A1u[ia], A1v[ia], m1, m2); found = 1; pthread_mutex_unlock(&mu); break; }
            u64 pw[9]; for (int i = 0; i < 9; i++) pw[i] = proj(P, w9[i]);  (void)pw;
            // P = L5*L6, L in span(x(6), a1, a2): 8-bit masks
            u64 w8[8]; for (int i = 0; i < 6; i++) w8[i] = X[i]; w8[6] = a1; w8[7] = a2;
            u64 lt[256]; for (int m = 0; m < 256; m++) { u64 r = 0; for (int i = 0; i < 8; i++) if (m >> i & 1) r ^= w8[i]; lt[m] = r; }
            for (int n5 = 1; n5 < 256 && !found; n5++) for (int n6 = n5 + 1; n6 < 256; n6++) {
                int n7 = n5 ^ n6; if (n7 < n6) continue;
                u64 PP = lt[n5] & lt[n6];
                u64 v[9]; for (int i = 0; i < 9; i++) v[i] = proj(P, PP & w9[i]);
                if (in_span(v, 9, fr)) {
                    pthread_mutex_lock(&mu);
                    if (!found) printf("FOUND a1=(%d,%d) a2=(%d,%d) P=(%d,%d)\n", A1u[ia], A1v[ia], m1, m2, n5, n6);
                    found = 1; pthread_mutex_unlock(&mu); break;
                }
            }
        }
        fprintf(stderr, "a1 %d/%d done (t%ld)\n", ia, NA1, tid);
    }
    return 0;
}
int main(int argc, char **argv) {
    const char *s = argv[1]; F = 0; for (int i = 0; i < 64; i++) if (s[i] == '1') F |= 1ull << i;
    NTH = argc > 2 ? atoi(argv[2]) : 4;
    for (int i = 0; i < 6; i++) { X[i] = 0; for (int x = 0; x < 64; x++) if (x >> i & 1) X[i] |= 1ull << x; }
    NA1 = 0; for (int u = 1; u < 64; u++) for (int v = u + 1; v < 64; v++) if ((u ^ v) > v) { A1u[NA1] = u; A1v[NA1] = v; NA1++; }
    fprintf(stderr, "a1 subspaces %d\n", NA1);
    pthread_t th[16]; for (long i = 0; i < NTH; i++) pthread_create(&th[i], 0, work, (void *)i);
    for (int i = 0; i < NTH; i++) pthread_join(th[i], 0);
    printf(found ? "done: found\n" : "done: NONE\n");
    return 0;
}
