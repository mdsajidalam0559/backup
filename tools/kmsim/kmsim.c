// kmsim: bit-sliced value simulator for kickmix .kmx circuits, with per-gate firing statistics.
//
// Tracks qubit and classical-bit VALUES only (phases are ignored), W*64 shots at a time.
// For every Toffoli-like gate (CCX, CCZ, CSWAP) it counts the shots on which the gate "fires":
//   CCX a b t / CCZ a b c : all controls 1 (and the active condition holds)
//   CSWAP c a b           : c = 1 and a != b (and the condition holds)
// A gate that never fires is the identity on every simulated shot (phase gates too, for CCZ).
//
// Usage: kmsim CIRCUIT.kmx INPUTS.bin OUT.bin [seed]
//   INPUTS.bin: int32 nbatches, int32 W, int32 n_in_q, int32 n_in_b,
//               int32 qids[n_in_q], int32 bids[n_in_b], then per batch:
//               uint64 qwords[n_in_q][W], uint64 bwords[n_in_b][W]
//   OUT.bin:    int64 n_toff, uint64 fires[n_toff], int64 line_of_toff[n_toff],
//               int64 nshots, uint64 bad_value_shots (input not restored), uint64 dirty_shots (scratch != 0)
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { OP_CX, OP_X, OP_SWAP, OP_CSWAP, OP_CCX, OP_CCZ, OP_HMR, OP_R, OP_BS0, OP_BS1, OP_BINV, OP_PUSH, OP_POP, OP_PHASE };

typedef struct __attribute__((packed)) { uint8_t op; int32_t a, b, c, cond; } Op;

static int W;  // 64-bit words per register (W*64 shots)

static int parse_id(const char *t, char kind) {
    if (t[0] != kind) { fprintf(stderr, "bad token %s (want %c)\n", t, kind); exit(2); }
    return atoi(t + 1);
}

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: kmsim circuit.kmx inputs.bin out.bin [seed]\n"); return 2; }
    uint64_t seed = argc > 4 ? strtoull(argv[4], 0, 10) : 12345;
    FILE *f = fopen(argv[1], "r");
    if (!f) { perror("circuit"); return 2; }
    size_t cap = 1 << 20, n = 0; Op *ops = malloc(cap * sizeof(Op));
    int64_t *toff_line = NULL; size_t ntoff = 0, toffcap = 0;
    int maxq = -1, maxb = -1;
    char line[512]; int64_t lineno = 0, body = 0;
    while (fgets(line, sizeof line, f)) {
        lineno++;
        if (!strncmp(line, "APPEND_TO_REGISTER", 18) || !strncmp(line, "REGISTER", 8) || line[0] == '#' || line[0] == '\n') continue;
        char *tok[8]; int nt = 0; char *save;
        for (char *p = strtok_r(line, " \t\r\n", &save); p && nt < 8; p = strtok_r(0, " \t\r\n", &save)) tok[nt++] = p;
        if (!nt) continue;
        Op o = {0, -1, -1, -1, -1};
        int nargs = nt;
        if (nt >= 2 && !strcmp(tok[nt - 2], "if")) { o.cond = parse_id(tok[nt - 1], 'b'); nargs = nt - 2; }
        const char *m = tok[0];
        if (!strcmp(m, "CX")) { o.op = OP_CX; o.a = parse_id(tok[1], 'q'); o.b = parse_id(tok[2], 'q'); }
        else if (!strcmp(m, "X")) { o.op = OP_X; o.a = parse_id(tok[1], 'q'); }
        else if (!strcmp(m, "SWAP")) { o.op = OP_SWAP; o.a = parse_id(tok[1], 'q'); o.b = parse_id(tok[2], 'q'); }
        else if (!strcmp(m, "CSWAP")) { o.op = OP_CSWAP; o.a = parse_id(tok[1], 'q'); o.b = parse_id(tok[2], 'q'); o.c = parse_id(tok[3], 'q'); }
        else if (!strcmp(m, "CCX")) { o.op = OP_CCX; o.a = parse_id(tok[1], 'q'); o.b = parse_id(tok[2], 'q'); o.c = parse_id(tok[3], 'q'); }
        else if (!strcmp(m, "CCZ")) { o.op = OP_CCZ; o.a = parse_id(tok[1], 'q'); o.b = parse_id(tok[2], 'q'); o.c = parse_id(tok[3], 'q'); }
        else if (!strcmp(m, "HMR")) { o.op = OP_HMR; o.a = parse_id(tok[1], 'q'); o.b = parse_id(tok[2], 'b'); }
        else if (!strcmp(m, "R")) { o.op = OP_R; o.a = parse_id(tok[1], 'q'); }
        else if (!strcmp(m, "BIT_STORE0")) { o.op = OP_BS0; o.a = parse_id(tok[1], 'b'); }
        else if (!strcmp(m, "BIT_STORE1")) { o.op = OP_BS1; o.a = parse_id(tok[1], 'b'); }
        else if (!strcmp(m, "BIT_INVERT")) { o.op = OP_BINV; o.a = parse_id(tok[1], 'b'); }
        else if (!strcmp(m, "PUSH_CONDITION")) { o.op = OP_PUSH; if (o.cond < 0) { fprintf(stderr, "PUSH without if\n"); return 2; } }
        else if (!strcmp(m, "POP_CONDITION")) { o.op = OP_POP; }
        else if (!strcmp(m, "Z") || !strcmp(m, "CZ") || !strcmp(m, "NEG") || !strcmp(m, "Z_POW")) { o.op = OP_PHASE; }
        else { fprintf(stderr, "unknown op %s at line %lld\n", m, (long long)lineno); return 2; }
        (void)nargs;
        if (o.op != OP_PHASE) {
            int ids[3] = {o.a, o.b, o.c};
            for (int i = 0; i < 3; i++) if (ids[i] >= 0) {
                int isbit = (o.op == OP_BS0 || o.op == OP_BS1 || o.op == OP_BINV) || (o.op == OP_HMR && i == 1);
                if (isbit) { if (ids[i] > maxb) maxb = ids[i]; } else if (ids[i] > maxq) maxq = ids[i];
            }
            if (o.cond > maxb) maxb = o.cond;
        }
        if (o.op == OP_CCX || o.op == OP_CCZ || o.op == OP_CSWAP) {
            if (ntoff == toffcap) { toffcap = toffcap ? 2 * toffcap : 1 << 16; toff_line = realloc(toff_line, toffcap * 8); }
            toff_line[ntoff++] = body;
        }
        if (n == cap) { cap *= 2; ops = realloc(ops, cap * sizeof(Op)); }
        ops[n++] = o; body++;
    }
    fclose(f);
    fprintf(stderr, "parsed %zu ops, %zu toffoli-like, max q%d b%d\n", n, ntoff, maxq, maxb);

    FILE *fi = fopen(argv[2], "rb");
    if (!fi) { perror("inputs"); return 2; }
    int32_t hdr[4]; if (fread(hdr, 4, 4, fi) != 4) return 3;
    int nb = hdr[0]; W = hdr[1]; int niq = hdr[2], nib = hdr[3];
    int32_t *qids = malloc(4 * niq), *bids = malloc(4 * nib);
    if (fread(qids, 4, niq, fi) != (size_t)niq || fread(bids, 4, nib, fi) != (size_t)nib) return 3;
    int NQ = maxq + 1, NB = maxb + 1;
    for (int i = 0; i < niq; i++) if (qids[i] >= NQ) NQ = qids[i] + 1;
    for (int i = 0; i < nib; i++) if (bids[i] >= NB) NB = bids[i] + 1;
    uint64_t *Q = malloc((size_t)NQ * W * 8), *B = malloc((size_t)NB * W * 8);
    uint64_t *qin = malloc((size_t)niq * W * 8), *bin = malloc((size_t)nib * W * 8);
    char *is_input_q = calloc(NQ, 1); for (int i = 0; i < niq; i++) is_input_q[qids[i]] = 1;
    uint64_t *fires = calloc(ntoff, 8);
    enum { MAXD = 256 };
    uint64_t *stack = malloc((size_t)(MAXD + 1) * W * 8);
    uint64_t *tmp = malloc((size_t)W * 8);
    uint64_t rs = seed * 0x9E3779B97F4A7C15ull + 1;
    uint64_t bad_value = 0, dirty = 0, nshots = 0;
    // Optional width probe: env KMSIM_PROBE_EVERY=P records, every P ops, the set of qubits that are
    // nonzero on at least one shot (OR over batches), written to OUT.bin.probe as uint8 [nprobe][NQ].
    size_t probe_every = getenv("KMSIM_PROBE_EVERY") ? strtoull(getenv("KMSIM_PROBE_EVERY"), 0, 10) : 0;
    size_t nprobe = probe_every ? n / probe_every + 1 : 0;
    uint8_t *probe = nprobe ? calloc(nprobe * (size_t)NQ, 1) : NULL;

    for (int bt = 0; bt < nb; bt++) {
        if (fread(qin, 8, (size_t)niq * W, fi) != (size_t)niq * W) return 3;
        if (fread(bin, 8, (size_t)nib * W, fi) != (size_t)nib * W) return 3;
        memset(Q, 0, (size_t)NQ * W * 8); memset(B, 0, (size_t)NB * W * 8);
        for (int i = 0; i < niq; i++) memcpy(Q + (size_t)qids[i] * W, qin + (size_t)i * W, W * 8);
        for (int i = 0; i < nib; i++) memcpy(B + (size_t)bids[i] * W, bin + (size_t)i * W, W * 8);
        int depth = 0;
        uint64_t *cur = stack;  // current active mask
        for (int w = 0; w < W; w++) cur[w] = ~0ull;
        size_t ti = 0;
        for (size_t k = 0; k < n; k++) {
            if (probe_every && k % probe_every == 0) {
                uint8_t *row = probe + (k / probe_every) * (size_t)NQ;
                for (int q = 0; q < NQ; q++) {
                    uint64_t acc = 0; const uint64_t *qq = Q + (size_t)q * W;
                    for (int w = 0; w < W; w++) acc |= qq[w];
                    if (acc) row[q] = 1;
                }
            }
            const Op *o = &ops[k];
            const uint64_t *m = cur;
            if (o->cond >= 0 && o->op != OP_PUSH) {
                const uint64_t *c = B + (size_t)o->cond * W;
                for (int w = 0; w < W; w++) tmp[w] = cur[w] & c[w];
                m = tmp;
            }
            uint64_t *qa = o->a >= 0 ? Q + (size_t)o->a * W : 0;
            uint64_t *qb = o->b >= 0 ? Q + (size_t)o->b * W : 0;
            uint64_t *qc = o->c >= 0 ? Q + (size_t)o->c * W : 0;
            switch (o->op) {
            case OP_CX: for (int w = 0; w < W; w++) qb[w] ^= qa[w] & m[w]; break;
            case OP_X: for (int w = 0; w < W; w++) qa[w] ^= m[w]; break;
            case OP_SWAP: for (int w = 0; w < W; w++) { uint64_t d = (qa[w] ^ qb[w]) & m[w]; qa[w] ^= d; qb[w] ^= d; } break;
            case OP_CSWAP: { uint64_t cnt = 0; for (int w = 0; w < W; w++) { uint64_t d = (qb[w] ^ qc[w]) & qa[w] & m[w]; cnt += __builtin_popcountll(d); qb[w] ^= d; qc[w] ^= d; } fires[ti++] += cnt; } break;
            case OP_CCX: { uint64_t cnt = 0; for (int w = 0; w < W; w++) { uint64_t d = qa[w] & qb[w] & m[w]; cnt += __builtin_popcountll(d); qc[w] ^= d; } fires[ti++] += cnt; } break;
            case OP_CCZ: { uint64_t cnt = 0; for (int w = 0; w < W; w++) cnt += __builtin_popcountll(qa[w] & qb[w] & qc[w] & m[w]); fires[ti++] += cnt; } break;
            case OP_HMR: { uint64_t *bb = B + (size_t)o->b * W; for (int w = 0; w < W; w++) {
                rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; bb[w] = (bb[w] & ~m[w]) | (rs & m[w]); qa[w] &= ~m[w]; } } break;
            case OP_R: for (int w = 0; w < W; w++) qa[w] &= ~m[w]; break;
            case OP_BS0: { uint64_t *bb = B + (size_t)o->a * W; for (int w = 0; w < W; w++) bb[w] &= ~m[w]; } break;
            case OP_BS1: { uint64_t *bb = B + (size_t)o->a * W; for (int w = 0; w < W; w++) bb[w] |= m[w]; } break;
            case OP_BINV: { uint64_t *bb = B + (size_t)o->a * W; for (int w = 0; w < W; w++) bb[w] ^= m[w]; } break;
            case OP_PUSH: { if (depth >= MAXD) { fprintf(stderr, "condition stack overflow\n"); return 4; }
                const uint64_t *c = B + (size_t)o->cond * W; uint64_t *nx = stack + (size_t)(depth + 1) * W;
                for (int w = 0; w < W; w++) nx[w] = cur[w] & c[w]; depth++; cur = nx; } break;
            case OP_POP: if (depth <= 0) { fprintf(stderr, "condition stack underflow\n"); return 4; } depth--; cur = stack + (size_t)depth * W; break;
            default: break;
            }
        }
        // End-of-shot checks: inputs restored, all other qubits zero.
        for (int w = 0; w < W; w++) {
            uint64_t badv = 0, dz = 0;
            for (int i = 0; i < niq; i++) badv |= Q[(size_t)qids[i] * W + w] ^ qin[(size_t)i * W + w];
            for (int q = 0; q < NQ; q++) if (!is_input_q[q]) dz |= Q[(size_t)q * W + w];
            bad_value += __builtin_popcountll(badv); dirty += __builtin_popcountll(dz & ~badv);
        }
        nshots += (uint64_t)W * 64;
        fprintf(stderr, "batch %d/%d done\n", bt + 1, nb);
    }
    fclose(fi);
    FILE *fo = fopen(argv[3], "wb");
    int64_t nt64 = ntoff, ns64 = nshots;
    fwrite(&nt64, 8, 1, fo); fwrite(fires, 8, ntoff, fo); fwrite(toff_line, 8, ntoff, fo);
    fwrite(&ns64, 8, 1, fo); fwrite(&bad_value, 8, 1, fo); fwrite(&dirty, 8, 1, fo);
    fclose(fo);
    if (nprobe) {
        char path[4096]; snprintf(path, sizeof path, "%s.probe", argv[3]);
        FILE *fp = fopen(path, "wb");
        int64_t hdr2[3] = {(int64_t)nprobe, (int64_t)NQ, (int64_t)probe_every};
        fwrite(hdr2, 8, 3, fp); fwrite(probe, 1, nprobe * (size_t)NQ, fp); fclose(fp);
    }
    fprintf(stderr, "shots %llu: input not restored %llu, dirty scratch %llu\n",
            (unsigned long long)nshots, (unsigned long long)bad_value, (unsigned long long)dirty);
    return 0;
}
