// Flip-graph random walk for bilinear decompositions over GF(2) (Kauers-Moosbauer style).
// A decomposition is a list of rank-one terms (u, v, w): u, v are masks over the 24 input bits of a and b,
// w is the output vector; the bilinear map is out(a, b) = XOR_l [<u_l, a> * <v_l, b>] w_l.
//
// Moves (all preserve the tensor):
//   flip  (u,v1,w1)+(u,v2,w2) -> (u, v1^v2, w1) + (u, v2, w2^w1)   and the same for a shared v or w.
//   plus  (a,b,c)+(a',b',c')  -> (a^a',b,c) + (a',b^b',c) + (a',b',c^c')   (rank +1, creates shared factors)
//   reduce: drop terms with a zero factor; merge terms sharing two factors.
// Usage: flip IN.txt OUT_PREFIX seed steps max_excess
//   IN.txt: first line "r", then r lines "u v w" (decimal). Writes OUT_PREFIX_rank<r>.txt for each new best.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXT 4096
typedef struct { uint32_t f[3]; } Term;
static Term T[MAXT];
static int r;
static uint64_t rs;
static inline uint64_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }

static uint32_t target[24][24];

static int verify(void) {
    for (int i = 0; i < 24; i++) for (int j = 0; j < 24; j++) {
        uint32_t o = 0;
        for (int l = 0; l < r; l++) if ((T[l].f[0] >> i & 1) && (T[l].f[1] >> j & 1)) o ^= T[l].f[2];
        if (o != target[i][j]) return 0;
    }
    return 1;
}

static void del(int l) { T[l] = T[--r]; }

// Reduce around term l (just modified): zero factor -> delete; shares two factors with m -> merge.
static void reduce(int l) {
    for (;;) {
        if (l >= r) return;
        if (!T[l].f[0] || !T[l].f[1] || !T[l].f[2]) { del(l); return; }
        int merged = 0;
        for (int m = 0; m < r && !merged; m++) {
            if (m == l) continue;
            for (int p = 0; p < 3; p++) {
                int q = (p + 1) % 3, s = (p + 2) % 3;
                if (T[l].f[q] == T[m].f[q] && T[l].f[s] == T[m].f[s]) {
                    T[l].f[p] ^= T[m].f[p];
                    del(m);
                    if (l == r) l = m;  // l was moved into slot m
                    merged = 1;
                    break;
                }
            }
        }
        if (!merged) return;
    }
}

static void save(const char *prefix) {
    char path[512]; snprintf(path, sizeof path, "%s_rank%d.txt", prefix, r);
    FILE *f = fopen(path, "w"); fprintf(f, "%d\n", r);
    for (int l = 0; l < r; l++) fprintf(f, "%u %u %u\n", T[l].f[0], T[l].f[1], T[l].f[2]);
    fclose(f);
}

int main(int argc, char **argv) {
    if (argc < 6) { fprintf(stderr, "usage: flip IN.txt OUT_PREFIX seed steps max_excess [target.txt]\n"); return 2; }
    FILE *f = fopen(argv[1], "r");
    if (fscanf(f, "%d", &r) != 1) return 3;
    for (int l = 0; l < r; l++) if (fscanf(f, "%u %u %u", &T[l].f[0], &T[l].f[1], &T[l].f[2]) != 3) return 3;
    fclose(f);
    // Target tensor = the input decomposition's tensor (so verification checks invariance).
    for (int i = 0; i < 24; i++) for (int j = 0; j < 24; j++) {
        uint32_t o = 0;
        for (int l = 0; l < r; l++) if ((T[l].f[0] >> i & 1) && (T[l].f[1] >> j & 1)) o ^= T[l].f[2];
        target[i][j] = o;
    }
    rs = strtoull(argv[3], 0, 10) * 0x9E3779B97F4A7C15ull + 7;
    long long steps = atoll(argv[4]);
    int start = r, best = r, excess = atoi(argv[5]);
    long long since_best = 0;
    for (long long s = 0; s < steps; s++) {
        // Try a flip: random term l, random factor p, find partners sharing f[p].
        int l = rnd() % r, p = rnd() % 3;
        int cand[MAXT], nc = 0;
        for (int m = 0; m < r; m++) if (m != l && T[m].f[p] == T[l].f[p]) cand[nc++] = m;
        if (nc) {
            int m = cand[rnd() % nc];
            int q = (p + 1 + (rnd() & 1)) % 3, s2 = 3 - p - q;   // flip on (q, s2)
            T[l].f[q] ^= T[m].f[q];
            T[m].f[s2] ^= T[l].f[s2];
            int lo = l < m ? l : m, hi = l < m ? m : l;
            reduce(hi); reduce(lo);
        } else if (r < best + excess || r < start) {
            // Plus transition on a random pair (rank +1).
            int a = rnd() % r, b = rnd() % r;
            if (a == b) continue;
            Term x = T[a], y = T[b];
            T[a].f[0] = x.f[0] ^ y.f[0];
            T[b].f[1] = x.f[1] ^ y.f[1]; T[b].f[0] = y.f[0]; T[b].f[2] = x.f[2];
            T[r].f[0] = y.f[0]; T[r].f[1] = y.f[1]; T[r].f[2] = x.f[2] ^ y.f[2]; r++;
            reduce(r - 1); reduce(b < a ? a : b); reduce(a < b ? a : b);
        }
        since_best++;
        if (r < best) {
            if (!verify()) { fprintf(stderr, "VERIFY FAILED at step %lld\n", s); return 5; }
            best = r; since_best = 0; save(argv[2]);
            fprintf(stderr, "step %lld: new best rank %d (verified)\n", s, best); fflush(stderr);
        }
        if (since_best > 50000000LL && r > best + excess) {
            // Restart from the best known decomposition.
            char path[512]; snprintf(path, sizeof path, "%s_rank%d.txt", argv[2], best);
            FILE *g = fopen(path, "r");
            if (g) { if (fscanf(g, "%d", &r) == 1) for (int l2 = 0; l2 < r; l2++) if (fscanf(g, "%u %u %u", &T[l2].f[0], &T[l2].f[1], &T[l2].f[2]) != 3) break; fclose(g); }
            since_best = 0;
        }
        if ((s & ((1LL << 26) - 1)) == 0) { fprintf(stderr, "step %lld rank %d best %d\n", s, r, best); fflush(stderr); }
    }
    fprintf(stderr, "done: best rank %d (start %d)\n", best, start);
    return 0;
}
