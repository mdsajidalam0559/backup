// anf: exact algebraic-normal-form value numbering (GF(2), x^2 = x) over a kickmix .kmb.
// Atoms: register inputs, HMR outcomes, and opaque atoms (for forms that exceed the size caps; an opaque atom is
// keyed by the exact canonical form it replaces, so equal forms still get equal atoms). A form is the exact XOR of
// canonical monomials, so form equality is Boolean-function equality over the atoms (sound and, below the caps,
// complete for identities that follow from x^2 = x, distributivity, associativity and commutativity).
// Outputs:
//   OUT.iv   : binary idle-zero intervals: per record uint32 q, uint64 s (first idle op), uint64 e (next touch op)
//   OUT.ccx  : binary unconditioned depth-0 CCX: uint64 k, uint32 a, b, t, uint64 h0, h1 (product form hash),
//              uint8 flags (1 = product is affine in (a, b) i.e. linear-degenerate)
//   OUT.hmr  : text: HMR op, qubit, later op, later qubit (first later write whose form equals the measured form)
// Usage: anf CIRCUIT.kmb OUTPREFIX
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
typedef vector<uint32_t> Form;   // sorted monomial ids; empty = 0; {0} = 1
static uint64_t smx(uint64_t x) { x += 0x9E3779B97F4A7C15ull; x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull; x = (x ^ (x >> 27)) * 0x94D049BB133111EBull; return x ^ (x >> 31); }
struct VH { size_t operator()(const vector<uint32_t> &v) const { uint64_t h = 0x12345 + v.size(); for (uint32_t x : v) h = smx(h ^ x); return h; } };
static vector<vector<uint32_t>> mons;            // monomial id -> sorted atoms
static vector<uint64_t> monh0, monh1;
static unordered_map<vector<uint32_t>, uint32_t, VH> monid;
static uint32_t natoms = 0;
static unordered_map<vector<uint32_t>, uint32_t, VH> opaque;   // form -> atom
static long nopaque = 0;
static const size_t MAXTERMS = 64, MAXPAIRS = 4096, MAXDEG = 48;
#define SA 0x80000000u
static inline uint64_t ah0(uint32_t x) { return smx(0x9876 + 1) ^ 0; }
static uint64_t sah0(uint32_t x) { return smx(smx(0x9877) ^ x); }
static uint64_t sah1(uint32_t x) { return smx(smx(0x5556) ^ (x * 0x9E3779B97F4A7C15ull)); }
static vector<uint32_t> tmpm1(1);
static const vector<uint32_t> &MON(uint32_t id) { if (id & SA) { tmpm1[0] = id & ~SA; return tmpm1; } return mons[id]; }
static uint32_t intern_mon(vector<uint32_t> &&a) {
    if (a.size() == 1) return a[0] | SA;
    auto it = monid.find(a); if (it != monid.end()) return it->second;
    uint32_t id = mons.size(); monid.emplace(a, id);
    uint64_t h = 0x9876 + a.size(), g = 0x5555 + a.size(); for (uint32_t x : a) { h = smx(h ^ x); g = smx(g ^ (x * 0x9E3779B97F4A7C15ull)); }
    mons.push_back(std::move(a)); monh0.push_back(h); monh1.push_back(g); return id;
}
static uint32_t new_atom() { return natoms++; }
static Form atom_form(uint32_t a) { vector<uint32_t> m{a}; return Form{intern_mon(std::move(m))}; }
static Form ONEF;
static Form addf(const Form &f, const Form &g) {
    Form r; r.reserve(f.size() + g.size()); size_t i = 0, j = 0;
    while (i < f.size() && j < g.size()) { if (f[i] < g[j]) r.push_back(f[i++]); else if (g[j] < f[i]) r.push_back(g[j++]); else { i++; j++; } }
    while (i < f.size()) r.push_back(f[i++]); while (j < g.size()) r.push_back(g[j++]); return r;
}
static Form opaque_of(const Form &f) {
    auto it = opaque.find(f); uint32_t a;
    if (it != opaque.end()) a = it->second; else { a = new_atom(); opaque.emplace(f, a); nopaque++; }
    return atom_form(a);
}
static Form cap(Form &&f) { if (f.size() > MAXTERMS) return opaque_of(f); return std::move(f); }
static Form mulf(const Form &f, const Form &g) {
    if (f.empty() || g.empty()) return Form();
    if (f.size() == 1 && f[0] == 0) return g; if (g.size() == 1 && g[0] == 0) return f;
    if (f == g) return f;
    const Form *F1 = &f, *G1 = &g; Form fo, go;
    if (f.size() * g.size() > MAXPAIRS) { if (f.size() >= g.size()) { fo = opaque_of(f); F1 = &fo; } else { go = opaque_of(g); G1 = &go; }
        if (F1->size() * G1->size() > MAXPAIRS) { if (F1 == &f) { fo = opaque_of(f); F1 = &fo; } else { go = opaque_of(g); G1 = &go; } } }
    vector<uint32_t> acc; acc.reserve(F1->size() * G1->size());
    vector<uint32_t> tmp;
    for (uint32_t a : *F1) for (uint32_t b : *G1) {
        tmp.clear();
        if (a & SA) { if (b & SA) { uint32_t x = a & ~SA, y = b & ~SA; if (x == y) tmp.push_back(x); else { tmp.push_back(min(x, y)); tmp.push_back(max(x, y)); } }
            else { const auto &mb = mons[b]; uint32_t x = a & ~SA; tmp.reserve(mb.size() + 1); auto p = lower_bound(mb.begin(), mb.end(), x); tmp.insert(tmp.end(), mb.begin(), p); if (p == mb.end() || *p != x) tmp.push_back(x); tmp.insert(tmp.end(), p, mb.end()); } }
        else if (b & SA) { const auto &ma = mons[a]; uint32_t x = b & ~SA; tmp.reserve(ma.size() + 1); auto p = lower_bound(ma.begin(), ma.end(), x); tmp.insert(tmp.end(), ma.begin(), p); if (p == ma.end() || *p != x) tmp.push_back(x); tmp.insert(tmp.end(), p, ma.end()); }
        else { const auto &ma = mons[a], &mb = mons[b]; tmp.reserve(ma.size() + mb.size()); std::set_union(ma.begin(), ma.end(), mb.begin(), mb.end(), back_inserter(tmp)); }
        uint32_t id;
        if (tmp.size() > MAXDEG) { Form one{intern_mon(vector<uint32_t>(tmp))}; id = opaque_of(one)[0]; }
        else id = intern_mon(vector<uint32_t>(tmp));
        acc.push_back(id);
    }
    sort(acc.begin(), acc.end()); Form r; r.reserve(acc.size());
    for (size_t i = 0; i < acc.size();) { size_t j = i; while (j < acc.size() && acc[j] == acc[i]) j++; if ((j - i) & 1) r.push_back(acc[i]); i = j; }
    return cap(std::move(r));
}
static void fhash(const Form &f, uint64_t &h0, uint64_t &h1) { h0 = h1 = 0; for (uint32_t m : f) { if (m & SA) { h0 ^= sah0(m & ~SA); h1 ^= sah1(m & ~SA); } else { h0 ^= monh0[m]; h1 ^= monh1[m]; } } }
int main(int argc, char **argv) {
    int fd = open(argv[1], O_RDONLY); struct stat st; fstat(fd, &st);
    const uint8_t *D = (const uint8_t *)mmap(0, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    uint32_t hd[4]; memcpy(hd, D + 16, 16); uint32_t NQ = hd[1], NB = hd[2];
    const uint8_t *OPS = 0; size_t NOPS = 0; const uint32_t *Q3[3] = {0}, *Q2[2] = {0}, *Q1 = 0, *BT = 0, *CD = 0;
    vector<Form> qf(NQ), bf(NB);
    ONEF = Form{intern_mon(vector<uint32_t>())};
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
    vector<uint64_t> last(NQ, (uint64_t)-1); vector<uint8_t> zero(NQ); for (uint32_t q = 0; q < NQ; q++) zero[q] = qf[q].empty();
    // pending HMR forms: hash -> (op, q)
    struct PH { uint64_t k; uint32_t q; Form f; };
    unordered_map<uint64_t, vector<PH>> pend;
    auto touch = [&](uint32_t q, uint64_t k) { if (zero[q]) { uint64_t s = last[q] == (uint64_t)-1 ? 0 : last[q] + 1; fwrite(&q, 4, 1, fiv); fwrite(&s, 8, 1, fiv); fwrite(&k, 8, 1, fiv); } last[q] = k; };
    auto after = [&](uint32_t q, uint64_t k) { zero[q] = qf[q].empty();
        if (!pend.empty() && !qf[q].empty()) { uint64_t h0, h1; fhash(qf[q], h0, h1); auto it = pend.find(h0);
            if (it != pend.end()) { for (auto &e : it->second) if (e.q != q && e.f == qf[q]) fprintf(fhm, "%llu\t%u\t%llu\t%u\n", (unsigned long long)e.k, e.q, (unsigned long long)k, q); pend.erase(it); } } };
    vector<Form> stk(1); stk[0] = ONEF; int depth = 0;
    size_t i3 = 0, i2 = 0, i1 = 0, ib = 0, ic = 0;
    for (size_t k = 0; k < NOPS; k++) {
        uint8_t op = OPS[k];
        if (op == 0x81) { const Form &c = bf[CD[ic++] & IDM]; Form n = mulf(stk[depth], c); depth++; if ((int)stk.size() <= depth) stk.resize(depth + 1); stk[depth] = std::move(n); continue; }
        uint8_t base = op & 0x7F; Form mown; const Form *mp = &stk[depth]; bool condop = false;
        bool needm = (base == 0x11 || base == 0x12 || base == 0x21 || base == 0x22 || base == 0x31 || base == 0x32 || base == 0x50);
        if (op & 0x80) { uint32_t cb = CD[ic++] & IDM; if (needm) { mown = mulf(stk[depth], bf[cb]); mp = &mown; } condop = true; }
        const Form &m = *mp; bool cnd = condop || depth > 0;
        switch (base) {
        case 0x00: case 0x06: case 0x07: break;
        case 0x01: depth--; break;
        case 0x10: { uint32_t a = Q1[i1++] & IDM; touch(a, k); } break;
        case 0x11: { uint32_t a = Q1[i1++] & IDM; touch(a, k); qf[a] = addf(qf[a], m); after(a, k); } break;
        case 0x12: { uint32_t a = Q1[i1++] & IDM; touch(a, k); qf[a] = addf(qf[a], mulf(m, qf[a])); after(a, k); } break;
        case 0x20: { uint32_t a = Q2[0][i2] & IDM, b = Q2[1][i2] & IDM; i2++; touch(a, k); touch(b, k); } break;
        case 0x21: { uint32_t a = Q2[0][i2] & IDM, b = Q2[1][i2] & IDM; i2++; touch(a, k); touch(b, k); qf[b] = cap(addf(qf[b], mulf(m, qf[a]))); after(b, k); } break;
        case 0x22: { uint32_t a = Q2[0][i2] & IDM, b = Q2[1][i2] & IDM; i2++; touch(a, k); touch(b, k); Form d = mulf(m, addf(qf[a], qf[b])); qf[a] = cap(addf(qf[a], d)); qf[b] = cap(addf(qf[b], d)); after(a, k); after(b, k); } break;
        case 0x30: { uint32_t a = Q3[0][i3] & IDM, b = Q3[1][i3] & IDM, c = Q3[2][i3] & IDM; i3++; touch(a, k); touch(b, k); touch(c, k); } break;
        case 0x31: { uint32_t a = Q3[0][i3] & IDM, b = Q3[1][i3] & IDM, c = Q3[2][i3] & IDM; i3++; touch(a, k); touch(b, k); touch(c, k);
            Form p = mulf(qf[a], qf[b]);
            if (!cnd) { uint64_t h0, h1; fhash(p, h0, h1); uint8_t fl = (p.empty() || p == qf[a] || p == qf[b] || p == ONEF) ? 1 : 0;
                fwrite(&k, 8, 1, fcc); fwrite(&a, 4, 1, fcc); fwrite(&b, 4, 1, fcc); fwrite(&c, 4, 1, fcc); fwrite(&h0, 8, 1, fcc); fwrite(&h1, 8, 1, fcc); fwrite(&fl, 1, 1, fcc); }
            qf[c] = cap(addf(qf[c], cnd ? mulf(m, p) : p)); after(c, k); } break;
        case 0x32: { uint32_t a = Q3[0][i3] & IDM, b = Q3[1][i3] & IDM, c = Q3[2][i3] & IDM; i3++; touch(a, k); touch(b, k); touch(c, k);
            Form d = mulf(mulf(m, qf[a]), addf(qf[b], qf[c])); qf[b] = cap(addf(qf[b], d)); qf[c] = cap(addf(qf[c], d)); after(b, k); after(c, k); } break;
        // classical bits: exact for unconditioned stores/inverts, a fresh atom otherwise (sound: loses relations only)
        case 0x40: { uint32_t b = BT[ib++] & IDM; bf[b] = cnd ? atom_form(new_atom()) : Form(); } break;
        case 0x41: { uint32_t b = BT[ib++] & IDM; bf[b] = cnd ? atom_form(new_atom()) : ONEF; } break;
        case 0x42: { uint32_t b = BT[ib++] & IDM; if (cnd) bf[b] = atom_form(new_atom()); else { Form t = addf(bf[b], ONEF); bf[b] = (t.size() > 4) ? atom_form(new_atom()) : t; } } break;
        case 0x50: { uint32_t a = Q1[i1++] & IDM, b = BT[ib++] & IDM; touch(a, k);
            if (!cnd && !qf[a].empty()) { uint64_t h0, h1; fhash(qf[a], h0, h1); pend[h0].push_back(PH{k, a, qf[a]}); }
            Form r = atom_form(new_atom());
            bf[b] = cnd ? atom_form(new_atom()) : r; qf[a] = cap(addf(qf[a], mulf(m, qf[a]))); after(a, k); } break;
        default: fprintf(stderr, "op %02x\n", op); return 5;
        }
        if ((k & ((1u << 23) - 1)) == 0) fprintf(stderr, "k %zu monomials %zu opaque %ld atoms %u\n", k, mons.size(), nopaque, natoms);
    }
    for (uint32_t q = 0; q < NQ; q++) if (zero[q]) { uint64_t s = last[q] == (uint64_t)-1 ? 0 : last[q] + 1; uint64_t e = NOPS; fwrite(&q, 4, 1, fiv); fwrite(&s, 8, 1, fiv); fwrite(&e, 8, 1, fiv); }
    int nz = 0; for (uint32_t q = 0; q < NQ; q++) nz += !qf[q].empty();
    fprintf(stderr, "done: monomials %zu opaque %ld; nonzero-form qubits at end %d\n", mons.size(), nopaque, nz);
    fclose(fiv); fclose(fcc); fclose(fhm);
    return 0;
}
