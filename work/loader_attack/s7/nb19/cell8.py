# --- How often do these implications fail?  A bit-parallel value simulation of 4b572141 at every CCX / CCZ ---
# dqiscan (C, below) runs the circuit on sampled shots (syndromes drawn by the official sampler, random measurement
# outcomes) and counts, at each Toffoli-like gate, the shots where a rewrite would change the result.  For a CCX in a
# zero test  t = a AND NOT x  the rewrite CCX -> CX is wrong exactly when a = 1 (the bits before are all 0) and x = 1.
# Here: 16,384 shots of the official weight distribution and 16,384 of a stress distribution (error weight uniform in
# 0..35) that reaches the zero tests far more often.  Offline we ran 294,912 official and 262,144 stress shots.
SCAN_C = r'''/* Scan every CCZ / CCX of a DQI kmx circuit over sampled shots (values only) for redundant controls.
 * Usage: dqiscan circuit.kmx shots.bin out.txt
 *   shots.bin as for dqisim (int32 NW, 70*12 syndrome planes, 4095*12 MBUC planes).
 *   out.txt: one line per CCZ/CCX: "op kind a b c exec n_abc n_ab~c n_a~bc n_~abc" (CCZ) or "op CCX a b t exec n_ab n_a~b n_~ab" (CCX)
 * Derived from tools/dqisim.c (same gate semantics; HMR outcomes from xorshift).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#define NQ 1024
#define NB 700000
static int NW;
static uint64_t *Q, *B;
static uint64_t *stk[64]; static int sp = 0;
static uint64_t rs = 88172645463325252ULL;
static inline uint64_t xs(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
#define QP(q) (Q + (size_t)(q) * NW)
#define BP(b) (B + (size_t)(b) * NW)
#define PC(x) __builtin_popcountll(x)
int main(int argc, char **argv) {
    FILE *f = fopen(argv[1], "r"); FILE *fs = fopen(argv[2], "rb"); FILE *fo = fopen(argv[3], "w");
    if (argc > 4) rs ^= strtoull(argv[4], 0, 10) * 0x9E3779B97F4A7C15ULL;
    if (fread(&NW, 4, 1, fs) != 1) return 1;
    Q = calloc((size_t)NQ * NW, 8); B = calloc((size_t)NB * NW, 8);
    uint64_t *syn = malloc((size_t)70 * 12 * NW * 8), *mb = malloc((size_t)4095 * 12 * NW * 8);
    if (fread(syn, 8, (size_t)70 * 12 * NW, fs) != (size_t)70 * 12 * NW) return 2;
    if (fread(mb, 8, (size_t)4095 * 12 * NW, fs) != (size_t)4095 * 12 * NW) return 3;
    uint64_t *full = malloc(NW * 8); for (int w = 0; w < NW; w++) full[w] = ~0ULL;
    uint64_t *m = malloc(NW * 8);
    for (int i = 0; i < 64; i++) stk[i] = malloc(NW * 8);
    memcpy(stk[0], full, NW * 8); sp = 0;
    static int ritem_q[4200][16], ritem_isq[4200][16], rn[4200];
    static char line[512]; long n = 0;
    while (fgets(line, sizeof line, f)) {
        if (line[0] == '\n') continue;
        if (!strncmp(line, "APPEND_TO_REGISTER", 18)) {
            char it[32]; int r; sscanf(line + 19, "%31s r%d", it, &r);
            ritem_isq[r][rn[r]] = it[0] == 'q'; ritem_q[r][rn[r]] = atoi(it + 1); rn[r]++; continue;
        }
        if (!strncmp(line, "REGISTER", 8)) {
            int r; char nm[32]; sscanf(line + 9, "r%d \"%31[^\"]\"", &r, nm);
            int idx = atoi(nm + 1); uint64_t *src = nm[0] == 'S' ? syn + (size_t)idx * 12 * NW : mb + (size_t)idx * 12 * NW;
            for (int k = 0; k < rn[r]; k++) memcpy(ritem_isq[r][k] ? QP(ritem_q[r][k]) : BP(ritem_q[r][k]), src + (size_t)k * NW, NW * 8);
            continue;
        }
        char name[32]; int a[4], na = 0; int cb = -1; char *p = line; int k = 0;
        while (*p && *p != ' ' && *p != '\n' && k < 31) name[k++] = *p++;
        name[k] = 0;
        while (*p) {
            while (*p == ' ') p++;
            if (*p == 'q' || *p == 'b') { if (p[1] >= '0' && p[1] <= '9') a[na++] = atoi(p + 1); }
            else if (!strncmp(p, "if", 2)) { p += 2; while (*p == ' ') p++; cb = atoi(p + 1); }
            while (*p && *p != ' ' && *p != '\n') p++;
            if (*p == '\n') break;
        }
        memcpy(m, stk[sp], NW * 8);
        if (cb >= 0) for (int w = 0; w < NW; w++) m[w] &= BP(cb)[w];
        if (!strcmp(name, "CCZ")) {
            uint64_t *x = QP(a[0]), *y = QP(a[1]), *z = QP(a[2]); long ex = 0, c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            for (int w = 0; w < NW; w++) { uint64_t mm = m[w]; ex += PC(mm);
                c0 += PC(x[w] & y[w] & z[w] & mm); c1 += PC(x[w] & y[w] & ~z[w] & mm); c2 += PC(x[w] & ~y[w] & z[w] & mm); c3 += PC(~x[w] & y[w] & z[w] & mm); }
            fprintf(fo, "%ld CCZ %d %d %d %d %ld %ld %ld %ld %ld\n", n, a[0], a[1], a[2], cb, ex, c0, c1, c2, c3);
        } else if (!strcmp(name, "CCX")) {
            uint64_t *x = QP(a[0]), *y = QP(a[1]); long ex = 0, c0 = 0, c1 = 0, c2 = 0;
            for (int w = 0; w < NW; w++) { uint64_t mm = m[w]; ex += PC(mm); c0 += PC(x[w] & y[w] & mm); c1 += PC(x[w] & ~y[w] & mm); c2 += PC(~x[w] & y[w] & mm); }
            fprintf(fo, "%ld CCX %d %d %d %d %ld %ld %ld %ld\n", n, a[0], a[1], a[2], cb, ex, c0, c1, c2);
        }
        if (!strcmp(name, "CX")) { uint64_t *s = QP(a[0]), *t = QP(a[1]); for (int w = 0; w < NW; w++) t[w] ^= s[w] & m[w]; }
        else if (!strcmp(name, "CCX")) { uint64_t *x = QP(a[0]), *y = QP(a[1]), *t = QP(a[2]); for (int w = 0; w < NW; w++) t[w] ^= x[w] & y[w] & m[w]; }
        else if (!strcmp(name, "X")) { uint64_t *t = QP(a[0]); for (int w = 0; w < NW; w++) t[w] ^= m[w]; }
        else if (!strcmp(name, "BIT_INVERT")) { uint64_t *t = BP(a[0]); for (int w = 0; w < NW; w++) t[w] ^= m[w]; }
        else if (!strcmp(name, "HMR")) { uint64_t *t = QP(a[0]), *bb = BP(a[1]); for (int w = 0; w < NW; w++) { uint64_t r = xs(); bb[w] = (bb[w] & ~m[w]) | (r & m[w]); t[w] &= ~m[w]; } }
        else if (!strcmp(name, "R")) { uint64_t *t = QP(a[0]); for (int w = 0; w < NW; w++) t[w] &= ~m[w]; }
        else if (!strcmp(name, "SWAP")) { uint64_t *x = QP(a[0]), *y = QP(a[1]); for (int w = 0; w < NW; w++) { uint64_t t = (x[w] ^ y[w]) & m[w]; x[w] ^= t; y[w] ^= t; } }
        else if (!strcmp(name, "CSWAP")) { uint64_t *c = QP(a[0]), *x = QP(a[1]), *y = QP(a[2]); for (int w = 0; w < NW; w++) { uint64_t t = (x[w] ^ y[w]) & c[w] & m[w]; x[w] ^= t; y[w] ^= t; } }
        else if (!strcmp(name, "PUSH_CONDITION")) { sp++; memcpy(stk[sp], m, NW * 8); }
        else if (!strcmp(name, "POP_CONDITION")) { sp--; }
        else if (!strcmp(name, "BIT_STORE0")) { uint64_t *t = BP(a[0]); for (int w = 0; w < NW; w++) t[w] &= ~m[w]; }
        else if (!strcmp(name, "BIT_STORE1")) { uint64_t *t = BP(a[0]); for (int w = 0; w < NW; w++) t[w] |= m[w]; }
        n++;
    }
    fprintf(stderr, "ops simulated %ld\n", n);
    fclose(fo); return 0;
}
'''
open(f'{WORK}/dqiscan.c', 'w').write(SCAN_C)
subprocess.run(['gcc', '-O3', '-o', f'{WORK}/dqiscan', f'{WORK}/dqiscan.c'], check=True)
from dqi import verify_submission_dqi as vd
spec = vd.ProblemSpecDQI.benchmark_instance(); tables = vd.FieldTables(km.GF2Field(spec.degree))
w_off = vd.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
def write_shots(path, w, NW, seed):
    syn, mb, _ = vd.sample_shots(spec, tables, np.random.default_rng(seed), NW * 64, w)
    pk = lambda col: np.packbits(col.astype(np.uint8).reshape(NW, 64), axis=1, bitorder='little').view(np.uint64).ravel()
    with open(path, 'wb') as f:
        np.array([NW], np.int32).tofile(f)
        for i in range(syn.shape[1]):
            for b in range(12): pk((syn[:, i] >> b) & 1).tofile(f)
        for i in range(mb.shape[1]):
            for b in range(12): pk((mb[:, i] >> b) & 1).tofile(f)
CHAIN_A = [60139934 + 3 * i for i in range(24)]                     # the 24-bit zero test (op index, registers skipped)
EV_CHAIN = [53675113, 53675116, 53675119, 53675122, 53675125, 53675144, 53675147, 53675150, 53675153, 53675168,
            53675171, 53675174, 53675185, 53675188, 53675195]           # the 17-bit zero test that ends in evgendvorkin's CCZ
SCAN = {}
for tag, w, seed in (('official', w_off, 1), ('stress', np.full(len(w_off), 1 / len(w_off)), 2)):
    write_shots(f'{WORK}/shots.bin', w, 256, seed)
    subprocess.run([f'{WORK}/dqiscan', f'{WORK}/dqi_4b572141.kmx', f'{WORK}/shots.bin', f'{WORK}/scan_{tag}.txt', str(seed)], check=True)
    rows = {}
    for line in open(f'{WORK}/scan_{tag}.txt'):
        t = line.split(); rows[int(t[0])] = (t[1], [int(v) for v in t[6:]])
    SCAN[tag] = rows
    log(f'scan {tag}: {len(rows):,} Toffoli-like gates, mean executed per shot {sum(v[1][0] for v in rows.values()) / 16384:,.1f}')
os.remove(f'{WORK}/shots.bin'); os.remove(f'{WORK}/dqi_4b572141.kmx')
print('\n24-bit zero test: shots where the rewrite CCX -> CX at position j would be wrong (16,384 shots each)')
print('position ' + ''.join(f'{j:>5d}' for j in range(1, 25)))
for tag in SCAN:
    print(f'{tag:9s}' + ''.join(f'{SCAN[tag][o][1][2]:>5d}' for o in CHAIN_A))
print('rewritten:' + ''.join('    *' if j >= 17 else '     ' for j in range(1, 25)))
oz = SCAN['official'][46912469][1]
print(f"\nozertuu's CCZ: run on {oz[0]:,} official shots, all three controls 1 on {oz[1]} of them;  "
      f"evgendvorkin's CCZ: wrong on {SCAN['official'][53675199][1][2] + SCAN['stress'][53675199][1][2]} shots")
print('The counts halve from one position to the next, as for independent bits; positions 17 to 24 are never wrong here.')
EV_ALL = EV_CHAIN + [53675199]                                       # positions 1-15 (CCX) and 16 (evgendvorkin's CCZ)
print('\n17-bit zero test: shots where the rewrite at position j would be wrong (16,384 shots each)')
print('position ' + ''.join(f'{j:>5d}' for j in range(1, 17)))
for tag in SCAN:
    print(f'{tag:9s}' + ''.join(f'{SCAN[tag][o][1][2]:>5d}' for o in EV_ALL))
print('rewritten:' + ''.join('    *' if j >= 13 else '     ' for j in range(1, 17)) + '   (13-15 logiclab, 16 evgendvorkin)')
EV_WRONG = {tag: [SCAN[tag][o][1][2] for o in EV_ALL] for tag in SCAN}
A_WRONG = {tag: [SCAN[tag][o][1][2] for o in CHAIN_A] for tag in SCAN}