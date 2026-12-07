// anf2: exact algebraic-normal-form value numbering (GF(2), x^2 = x) over a kickmix .kmb, low-memory version.
// Forms = sorted vectors of canonical monomial ids (exact XOR sums). Atoms: register inputs, HMR outcomes, fresh
// atoms for classical bits written under a condition (sound: loses relations only), and opaque atoms that replace a
// form exceeding the size caps (keyed by the form's 128-bit hash, so equal forms map to equal atoms).
// Form equality => Boolean-function equality over the atoms (up to 2^-128 hash collisions in the interning tables).
// Outputs (PREFIX): .iv binary {u32 q, u64 s, u64 e} idle-zero intervals (wire idle on ops s..e-1, form 0, touched at e)
//                   .ccx binary {u64 k, u32 a, b, t, u64 h0, h1, u8 flag} unconditioned depth-0 CCX product hashes
//                   .hmr text   HMR op, qubit, later op, later qubit (later write whose form equals the measured form)
// Usage: anf2 CIRCUIT.kmb PREFIX
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <unordered_map>
#include <vector>
#include <string>
using namespace std;
#define IDM 0x1FFFFFFFu
#define SA 0x80000000u
typedef vector<uint32_t> Form;
static uint64_t smx(uint64_t x) { x += 0x9E3779B97F4A7C15ull; x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull; x = (x ^ (x >> 27)) * 0x94D049BB133111EBull; return x ^ (x >> 31); }
static vector<uint32_t> pool; static vector<uint64_t> moff; static vector<uint64_t> monh0, monh1;
static uint32_t natoms = 0; static long nopaque = 0;
struct HE2 { uint64_t h0, h1; uint32_t v; };
static HE2 *mtab, *otab; static const uint64_t mcap = 1ull << 26, ocap = 1ull << 24;
static const size_t MAXTERMS = 16, MAXPAIRS = 256, MAXDEG = 26;
static uint64_t sah0(uint32_t x) { return smx(smx(0x9877) ^ x); }
static uint64_t sah1(uint32_t x) { return smx(smx(0x5556) ^ (x * 0x9E3779B97F4A7C15ull)); }
static void mhash(const uint32_t *a, size_t n, uint64_t &h, uint64_t &g) { h = 0x9876 + n; g = 0x5555 + n; for (size_t i = 0; i < n; i++) { h = smx(h ^ a[i]); g = smx(g ^ (a[i] * 0x9E3779B97F4A7C15ull)); } }
static uint32_t intern_mon(const uint32_t *a, size_t n) {
    if (n == 1) return a[0] | SA;
    uint64_t h, g; mhash(a, n, h, g); uint64_t i = (h ^ g) & (mcap - 1);
    while (mtab[i].v != UINT32_MAX) { if (mtab[i].h0 == h && mtab[i].h1 == g) return mtab[i].v; i = (i + 1) & (mcap - 1); }
    uint32_t id = monh0.size(); if ((uint64_t)id * 10 > mcap * 7) { fprintf(stderr, "monomial table full\n"); exit(7); }
    mtab[i].h0 = h; mtab[i].h1 = g; mtab[i].v = id;
    pool.insert(pool.end(), a, a + n); moff.push_back(pool.size()); monh0.push_back(h); monh1.push_back(g); return id;
}
static inline void monv(uint32_t id, const uint32_t *&p, size_t &n, uint32_t &one) { if (id & SA) { one = id & ~SA; p = &one; n = 1; } else { p = pool.data() + moff[id]; n = moff[id + 1] - moff[id]; } }
static void fhash(const Form &f, uint64_t &h0, uint64_t &h1) { h0 = h1 = 0; for (uint32_t m : f) { if (m & SA) { h0 ^= sah0(m & ~SA); h1 ^= sah1(m & ~SA); } else { h0 ^= monh0[m]; h1 ^= monh1[m]; } } }
static uint32_t new_atom() { return natoms++; }
static Form atom_form(uint32_t a) { return Form{a | SA}; }
static Form ONEF;
static Form addf(const Form &f, const Form &g) {
    Form r; r.reserve(f.size() + g.size()); size_t i = 0, j = 0;
    while (i < f.size() && j < g.size()) { if (f[i] < g[j]) r.push_back(f[i++]); else if (g[j] < f[i]) r.push_back(g[j++]); else { i++; j++; } }
    while (i < f.size()) r.push_back(f[i++]); while (j < g.size()) r.push_back(g[j++]); return r;
}
static Form opaque_of(const Form &f) {
    uint64_t h0, h1; fhash(f, h0, h1); uint64_t i = (h0 ^ (h1 * 3)) & (ocap - 1);
    while (otab[i].v != UINT32_MAX) { if (otab[i].h0 == h0 && otab[i].h1 == h1) return atom_form(otab[i].v); i = (i + 1) & (ocap - 1); }
    if ((uint64_t)nopaque * 10 > ocap * 7) { fprintf(stderr, "opaque table full\n"); exit(7); }
    uint32_t a = new_atom(); otab[i].h0 = h0; otab[i].h1 = h1; otab[i].v = a; nopaque++; return atom_form(a);
}
static Form cap(Form &&f) { if (f.size() > MAXTERMS) return opaque_of(f); return std::move(f); }
static Form mulf(const Form &f, const Form &g) {
    if (f.empty() || g.empty()) return Form();
    if (f.size() == 1 && f == ONEF) return g; if (g.size() == 1 && g == ONEF) return f;
    if (f == g) return f;
    Form fo, go; const Form *F1 = &f, *G1 = &g;
    if (F1->size() * G1->size() > MAXPAIRS) { if (F1->size() >= G1->size()) { fo = opaque_of(f); F1 = &fo; } else { go = opaque_of(g); G1 = &go; } }
    if (F1->size() * G1->size() > MAXPAIRS) { if (F1 == &f) { fo = opaque_of(f); F1 = &fo; } else { go = opaque_of(g); G1 = &go; } }
    static vector<uint32_t> acc, tmp; acc.clear();
    for (uint32_t a : *F1) for (uint32_t b : *G1) {
        const uint32_t *pa, *pb; size_t na, nb; uint32_t oa, ob; monv(a, pa, na, oa); monv(b, pb, nb, ob);
        tmp.clear(); std::set_union(pa, pa + na, pb, pb + nb, back_inserter(tmp));
        uint32_t id;
        if (tmp.size() > MAXDEG) { Form one{intern_mon(tmp.data(), tmp.size())}; id = opaque_of(one)[0]; }
        else id = tmp.empty() ? intern_mon(tmp.data(), 0) : intern_mon(tmp.data(), tmp.size());
        acc.push_back(id);
    }
    sort(acc.begin(), acc.end()); Form r;
    for (size_t i = 0; i < acc.size();) { size_t j = i; while (j < acc.size() && acc[j] == acc[i]) j++; if ((j - i) & 1) r.push_back(acc[i]); i = j; }
    return cap(std::move(r));
}
struct V128 { uint64_t a, b; };
#define WW 16
struct VB { uint64_t w[WW]; };
static void mon_big(uint32_t m, uint64_t *out) { uint64_t h0, h1; if (m & SA) { h0 = sah0(m & ~SA); h1 = sah1(m & ~SA); } else { h0 = monh0[m]; h1 = monh1[m]; }
    uint64_t x = h0 ^ (h1 * 0x9E3779B97F4A7C15ull); for (int i = 0; i < WW; i++) { x = smx(x + i + h1); out[i] ^= x; } }
static VB form_big(const Form &f) { VB r; memset(&r, 0, sizeof r); for (uint32_t m : f) mon_big(m, r.w); return r; }
static int span_big(vector<VB> &vec, const VB &t, vector<int> &used) {
    int n = vec.size(); int CW = (n + 63) / 64; vector<VB> bas; vector<int> piv; vector<vector<uint64_t>> comb;
    auto getbit = [](const VB &v, int p) { return (v.w[p >> 6] >> (p & 63)) & 1; };
    for (int i = 0; i < n; i++) { VB v = vec[i]; vector<uint64_t> c(CW, 0); c[i / 64] |= 1ull << (i % 64);
        for (size_t j = 0; j < bas.size(); j++) if (getbit(v, piv[j])) { for (int w = 0; w < WW; w++) v.w[w] ^= bas[j].w[w]; for (int w = 0; w < CW; w++) c[w] ^= comb[j][w]; }
        int p = -1; for (int w = 0; w < WW; w++) if (v.w[w]) { p = w * 64 + __builtin_ctzll(v.w[w]); break; }
        if (p < 0) continue; bas.push_back(v); piv.push_back(p); comb.push_back(c); }
    VB v = t; vector<uint64_t> c(CW, 0);
    for (size_t j = 0; j < bas.size(); j++) if (getbit(v, piv[j])) { for (int w = 0; w < WW; w++) v.w[w] ^= bas[j].w[w]; for (int w = 0; w < CW; w++) c[w] ^= comb[j][w]; }
    for (int w = 0; w < WW; w++) if (v.w[w]) return 0;
    used.clear(); for (int i = 0; i < n; i++) if (c[i / 64] >> (i % 64) & 1) used.push_back(i); return 1;
}
static int span_test(const vector<V128> &vec, V128 t, vector<int> &used) {
    int n = vec.size(); vector<V128> bas; vector<int> piv; vector<vector<uint64_t>> comb; int W = (n + 63) / 64;
    for (int i = 0; i < n; i++) { V128 v = vec[i]; vector<uint64_t> c(W, 0); c[i / 64] |= 1ull << (i % 64);
        for (size_t j = 0; j < bas.size(); j++) { int p = piv[j]; uint64_t bit = p < 64 ? (v.a >> p) & 1 : (v.b >> (p - 64)) & 1; if (bit) { v.a ^= bas[j].a; v.b ^= bas[j].b; for (int w = 0; w < W; w++) c[w] ^= comb[j][w]; } }
        if (!(v.a | v.b)) continue; int p = v.a ? __builtin_ctzll(v.a) : 64 + __builtin_ctzll(v.b); bas.push_back(v); piv.push_back(p); comb.push_back(c); }
    V128 v = t; vector<uint64_t> c(W, 0);
    for (size_t j = 0; j < bas.size(); j++) { int p = piv[j]; uint64_t bit = p < 64 ? (v.a >> p) & 1 : (v.b >> (p - 64)) & 1; if (bit) { v.a ^= bas[j].a; v.b ^= bas[j].b; for (int w = 0; w < W; w++) c[w] ^= comb[j][w]; } }
    if (v.a | v.b) return 0; used.clear(); for (int i = 0; i < n; i++) if (c[i / 64] >> (i % 64) & 1) used.push_back(i); return 1;
}
int main(int argc, char **argv) {
    int fd = open(argv[1], O_RDONLY); struct stat st; fstat(fd, &st);
    const uint8_t *D = (const uint8_t *)mmap(0, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    uint32_t hd[4]; memcpy(hd, D + 16, 16); uint32_t NQ = hd[1], NB = hd[2];
    mtab = (HE2 *)malloc(mcap * sizeof(HE2)); for (uint64_t i = 0; i < mcap; i++) mtab[i].v = UINT32_MAX;
    otab = (HE2 *)malloc(ocap * sizeof(HE2)); for (uint64_t i = 0; i < ocap; i++) otab[i].v = UINT32_MAX;
    pool.reserve(200000000); moff.reserve(60000000); monh0.reserve(60000000); monh1.reserve(60000000); moff.push_back(0); ONEF = Form{intern_mon(nullptr, 0)};
    const uint8_t *OPS = 0; size_t NOPS = 0; const uint32_t *Q3[3] = {0}, *Q2[2] = {0}, *Q1 = 0, *BT = 0, *CD = 0;
    vector<Form> qf(NQ), bf(NB);
    size_t pos = 104;
    while (pos < (size_t)st.st_size) { uint64_t pt, pl; memcpy(&pt, D + pos, 8); memcpy(&pl, D + pos + 8, 8); pos += 16;
        const uint8_t *p = D + pos;
        switch (pt) {
        case 0: { uint32_t nl, rl; memcpy(&nl, p, 4); memcpy(&rl, p + 4, 4);
            for (uint32_t i = 0; i < rl; i++) { uint32_t id; memcpy(&id, p + 8 + nl + 4 * i, 4); if (id >> 31) qf[id & IDM] = atom_form(new_atom()); else bf[id & IDM] = atom_form(new_atom()); } } break;
        case 1: OPS = p; NOPS = pl; break; case 2: Q3[0] = (const uint32_t *)p; break; case 3: Q3[1] = (const uint32_t *)p; break; case 4: Q3[2] = (const uint32_t *)p; break;
        case 5: Q2[0] = (const uint32_t *)p; break; case 6: Q2[1] = (const uint32_t *)p; break; case 7: Q1 = (const uint32_t *)p; break; case 8: BT = (const uint32_t *)p; break; case 9: CD = (const uint32_t *)p; break; }
        pos += pl; }
    string pre = argv[2];
    FILE *fiv = fopen((pre + ".iv").c_str(), "wb"), *fcc = fopen((pre + ".ccx").c_str(), "wb"), *fhm = fopen((pre + ".hmr").c_str(), "w");
    vector<uint64_t> qh0(NQ), qh1(NQ); for (uint32_t q = 0; q < NQ; q++) fhash(qf[q], qh0[q], qh1[q]);
    FILE *fca = fopen((pre + ".cand").c_str(), "w");
    vector<uint64_t> targets; { const char *e = getenv("HMRS"); if (e) { string t = e; size_t p0 = 0; while (p0 < t.size()) { size_t p1 = t.find(',', p0); if (p1 == string::npos) p1 = t.size(); targets.push_back(strtoull(t.substr(p0, p1 - p0).c_str(), 0, 10)); p0 = p1 + 1; } } }
    uint64_t every = getenv("EVERY") ? strtoull(getenv("EVERY"), 0, 10) : 500, horizon = getenv("HORIZON") ? strtoull(getenv("HORIZON"), 0, 10) : 20000000;
    struct TG { uint64_t k; uint32_t q; VB v; int done; }; vector<TG> act;
    FILE *fsp = fopen((pre + ".span").c_str(), "w");
    struct SN { uint64_t k; uint32_t q; VB v; int have; }; vector<SN> snaps; vector<pair<uint64_t,uint32_t>> tests;
    { const char *e = getenv("SNAPS"); if (e) { string t = e; size_t p0 = 0; while (p0 < t.size()) { size_t p1 = t.find(',', p0); if (p1 == string::npos) p1 = t.size(); string it = t.substr(p0, p1 - p0); size_t c = it.find(':'); SN s0; s0.k = strtoull(it.substr(0, c).c_str(), 0, 10); s0.q = atoi(it.substr(c + 1).c_str()); s0.have = 0; snaps.push_back(s0); p0 = p1 + 1; } } }
    { const char *e = getenv("TESTS"); if (e) { string t = e; size_t p0 = 0; while (p0 < t.size()) { size_t p1 = t.find(',', p0); if (p1 == string::npos) p1 = t.size(); string it = t.substr(p0, p1 - p0); size_t c = it.find(':'); tests.push_back({strtoull(it.substr(0, c).c_str(), 0, 10), (uint32_t)atoi(it.substr(c + 1).c_str())}); p0 = p1 + 1; } } }
    vector<uint64_t> last(NQ, (uint64_t)-1); vector<uint8_t> zero(NQ); for (uint32_t q = 0; q < NQ; q++) zero[q] = qf[q].empty();
    struct PH { uint64_t k; uint32_t q; uint64_t h1; };
    unordered_map<uint64_t, vector<PH>> pend;
    auto touch = [&](uint32_t q, uint64_t k) { if (zero[q]) { uint64_t s = last[q] == (uint64_t)-1 ? 0 : last[q] + 1; fwrite(&q, 4, 1, fiv); fwrite(&s, 8, 1, fiv); fwrite(&k, 8, 1, fiv); } last[q] = k; };
    uint64_t TH = getenv("TARGETHASH") ? strtoull(getenv("TARGETHASH"), 0, 10) : 0; int nth = 0;
    auto after = [&](uint32_t q, uint64_t k) { zero[q] = qf[q].empty(); fhash(qf[q], qh0[q], qh1[q]);
        if (TH && qh0[q] == TH && nth < 40) { nth++; fprintf(stderr, "TARGET form on q%u after op %llu\n", q, (unsigned long long)k); }
        if (!pend.empty() && !qf[q].empty()) { uint64_t h0, h1; fhash(qf[q], h0, h1); auto it = pend.find(h0);
            if (it != pend.end()) { for (auto &e : it->second) if (e.q != q && e.h1 == h1) fprintf(fhm, "%llu\t%u\t%llu\t%u\n", (unsigned long long)e.k, e.q, (unsigned long long)k, q); pend.erase(it); } } };
    vector<Form> stk(1); stk[0] = ONEF; int depth = 0;
    size_t i3 = 0, i2 = 0, i1 = 0, ib = 0, ic = 0;
    for (size_t k = 0; k < NOPS; k++) {
        uint8_t op = OPS[k];
        for (auto &sn : snaps) if (sn.k == k) { sn.v = form_big(qf[sn.q]); sn.have = 1; { uint64_t h0, h1; fhash(qf[sn.q], h0, h1); fprintf(fsp, "snap %llu q%u terms %zu hash %llu\n", (unsigned long long)k, sn.q, qf[sn.q].size(), (unsigned long long)h0);
            for (uint32_t mm : qf[sn.q]) { const uint32_t *p; size_t n; uint32_t one; monv(mm, p, n, one); fprintf(fsp, "  monomial:"); for (size_t i = 0; i < n; i++) { fprintf(fsp, " a%u[", p[i]); for (uint32_t w = 0; w < NQ; w++) if (qf[w].size() == 1 && qf[w][0] == (p[i] | SA)) fprintf(fsp, "q%u ", w); fprintf(fsp, "]"); } fprintf(fsp, "\n"); } } }
        for (auto &ts : tests) if (ts.first == k) {
            vector<VB> vec; vector<uint32_t> who; for (uint32_t q = 0; q < NQ; q++) if (q != ts.second && !qf[q].empty()) { vec.push_back(form_big(qf[q])); who.push_back(q); }
            vec.push_back(form_big(ONEF)); who.push_back(UINT32_MAX);
            VB self = form_big(ts.second < NQ ? qf[ts.second] : Form()); vector<int> used;
            fprintf(fsp, "test at %zu excl q%u: self-in-span %d\n", k, ts.second, span_big(vec, self, used));
            if (!used.empty() && span_big(vec, self, used)) { fprintf(fsp, "   self combo:"); for (int i : used) fprintf(fsp, " %s%u", who[i] == UINT32_MAX ? "ONE" : "q", who[i] == UINT32_MAX ? 0 : who[i]); fprintf(fsp, "\n"); }
            for (auto &sn : snaps) if (sn.have) { int r = span_big(vec, sn.v, used); fprintf(fsp, "   snap %llu q%u in span: %d", (unsigned long long)sn.k, sn.q, r);
                if (r) { fprintf(fsp, " via"); for (int i : used) fprintf(fsp, " %s%u", who[i] == UINT32_MAX ? "ONE" : "q", who[i] == UINT32_MAX ? 0 : who[i]); } fprintf(fsp, "\n"); }
            fflush(fsp);
        }
        if (op == 0x81) { Form n = mulf(stk[depth], bf[CD[ic++] & IDM]); depth++; if ((int)stk.size() <= depth) stk.resize(depth + 1); stk[depth] = std::move(n); continue; }
        uint8_t base = op & 0x7F; Form mown; const Form *mp = &stk[depth]; bool condop = false;
        bool needm = (base == 0x11 || base == 0x12 || base == 0x21 || base == 0x22 || base == 0x31 || base == 0x32 || base == 0x50);
        if (op & 0x80) { uint32_t cb = CD[ic++] & IDM; if (needm) { mown = mulf(stk[depth], bf[cb]); mp = &mown; } condop = true; }
        const Form &m = *mp; bool cnd = condop || depth > 0;
        switch (base) {
        case 0x00: case 0x06: case 0x07: break;
        case 0x01: depth--; break;
        case 0x10: { uint32_t a = Q1[i1++] & IDM; touch(a, k); } break;
        case 0x11: { uint32_t a = Q1[i1++] & IDM; touch(a, k); qf[a] = cap(addf(qf[a], m)); after(a, k); } break;
        case 0x12: { uint32_t a = Q1[i1++] & IDM; touch(a, k); qf[a] = cnd ? cap(addf(qf[a], mulf(m, qf[a]))) : Form(); after(a, k); } break;
        case 0x20: { uint32_t a = Q2[0][i2] & IDM, b = Q2[1][i2] & IDM; i2++; touch(a, k); touch(b, k); } break;
        case 0x21: { uint32_t a = Q2[0][i2] & IDM, b = Q2[1][i2] & IDM; i2++; touch(a, k); touch(b, k); qf[b] = cap(addf(qf[b], cnd ? mulf(m, qf[a]) : qf[a])); after(b, k); } break;
        case 0x22: { uint32_t a = Q2[0][i2] & IDM, b = Q2[1][i2] & IDM; i2++; touch(a, k); touch(b, k);
            if (!cnd) { swap(qf[a], qf[b]); } else { Form d = mulf(m, addf(qf[a], qf[b])); qf[a] = cap(addf(qf[a], d)); qf[b] = cap(addf(qf[b], d)); } after(a, k); after(b, k); } break;
        case 0x30: { uint32_t a = Q3[0][i3] & IDM, b = Q3[1][i3] & IDM, c = Q3[2][i3] & IDM; i3++; touch(a, k); touch(b, k); touch(c, k); } break;
        case 0x31: { uint32_t a = Q3[0][i3] & IDM, b = Q3[1][i3] & IDM, c = Q3[2][i3] & IDM; i3++; touch(a, k); touch(b, k); touch(c, k);
            Form p = mulf(qf[a], qf[b]);
            { Form d = cnd ? mulf(m, p) : p; uint64_t d0, d1, p0, p1; fhash(d, d0, d1); fhash(p, p0, p1);
              if (d.empty()) fprintf(fca, "%zu\tdead\t%d\n", k, (int)cnd);
              else if (p == qf[a] || p == qf[b] || p == ONEF) fprintf(fca, "%zu\tlinear\t%d\n", k, (int)cnd);
              else if (qh0[c] == d0 && qh1[c] == d1) fprintf(fca, "%zu\tunc0\t%d\n", k, (int)cnd);
              else { Form d1f = addf(d, ONEF); uint64_t e0, e1; fhash(d1f, e0, e1); if (qh0[c] == e0 && qh1[c] == e1) fprintf(fca, "%zu\tunc1\t%d\n", k, (int)cnd);
                else for (uint32_t w = 0; w < NQ; w++) if (w != c && qh0[w] == p0 && qh1[w] == p1) { fprintf(fca, "%zu\theld\t%d\t%u\n", k, (int)cnd, w); break; } } }
            if (!cnd) { uint64_t h0, h1; fhash(p, h0, h1); uint8_t fl = (p.empty() || p == qf[a] || p == qf[b] || p == ONEF) ? 1 : 0;
                fwrite(&k, 8, 1, fcc); fwrite(&a, 4, 1, fcc); fwrite(&b, 4, 1, fcc); fwrite(&c, 4, 1, fcc); fwrite(&h0, 8, 1, fcc); fwrite(&h1, 8, 1, fcc); fwrite(&fl, 1, 1, fcc); }
            qf[c] = cap(addf(qf[c], cnd ? mulf(m, p) : p)); after(c, k); } break;
        case 0x32: { uint32_t a = Q3[0][i3] & IDM, b = Q3[1][i3] & IDM, c = Q3[2][i3] & IDM; i3++; touch(a, k); touch(b, k); touch(c, k);
            Form d = mulf(mulf(m, qf[a]), addf(qf[b], qf[c])); qf[b] = cap(addf(qf[b], d)); qf[c] = cap(addf(qf[c], d)); after(b, k); after(c, k); } break;
        case 0x40: { uint32_t b = BT[ib++] & IDM; if (cnd) bf[b] = atom_form(new_atom()); else bf[b].clear(); } break;
        case 0x41: { uint32_t b = BT[ib++] & IDM; bf[b] = cnd ? atom_form(new_atom()) : ONEF; } break;
        case 0x42: { uint32_t b = BT[ib++] & IDM; if (cnd) bf[b] = atom_form(new_atom()); else { Form t = addf(bf[b], ONEF); if (t.size() > 4) bf[b] = atom_form(new_atom()); else bf[b] = std::move(t); } } break;
        case 0x50: { uint32_t a = Q1[i1++] & IDM, b = BT[ib++] & IDM; touch(a, k);
            if (!cnd && !qf[a].empty()) { uint64_t h0, h1; fhash(qf[a], h0, h1); pend[h0].push_back(PH{k, a, h1});
                if (std::find(targets.begin(), targets.end(), (uint64_t)k) != targets.end()) act.push_back(TG{k, a, form_big(qf[a]), 0}); }
            bf[b] = atom_form(new_atom());
            qf[a] = cnd ? cap(addf(qf[a], mulf(m, qf[a]))) : Form(); after(a, k); } break;
        default: fprintf(stderr, "op %02x\n", op); return 5;
        }
        if (!act.empty() && depth == 0 && k % every == 0) {
            vector<VB> vec; vector<uint32_t> who; for (uint32_t q = 0; q < NQ; q++) if (!qf[q].empty()) { vec.push_back(form_big(qf[q])); who.push_back(q); }
            vec.push_back(form_big(ONEF)); who.push_back(UINT32_MAX);
            vector<int> used;
            for (auto &t : act) if (!t.done && k > t.k) {
                if (k - t.k > horizon) { t.done = 2; fprintf(fsp, "%llu\tq%u\tNOT-FOUND within horizon\n", (unsigned long long)t.k, t.q); continue; }
                if (span_big(vec, t.v, used)) { t.done = 1; fprintf(fsp, "%llu\tq%u\tFOUND at %zu:", (unsigned long long)t.k, t.q, k); for (int i : used) { if (who[i] == UINT32_MAX) fprintf(fsp, " ONE"); else fprintf(fsp, " q%u", who[i]); } fprintf(fsp, "\n"); fflush(fsp); }
            }
        }
        if ((k & ((1u << 23) - 1)) == 0) fprintf(stderr, "k %zu monomials %zu pool %zu opaque %ld atoms %u\n", k, monh0.size(), pool.size(), nopaque, natoms);
    }
    for (uint32_t q = 0; q < NQ; q++) if (zero[q]) { uint64_t s = last[q] == (uint64_t)-1 ? 0 : last[q] + 1; uint64_t e = NOPS; fwrite(&q, 4, 1, fiv); fwrite(&s, 8, 1, fiv); fwrite(&e, 8, 1, fiv); }
    int nz = 0; for (uint32_t q = 0; q < NQ; q++) nz += !qf[q].empty();
    fprintf(stderr, "done: monomials %zu opaque %ld atoms %u; nonzero-form qubits at end %d\n", monh0.size(), nopaque, natoms, nz);
    fclose(fiv); fclose(fcc); fclose(fhm); fclose(fca); fclose(fsp);
    return 0;
}
