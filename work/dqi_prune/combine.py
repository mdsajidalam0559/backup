import glob
R0 = 1.1912604648115832; Q2 = 900 ** 2
t1 = {}; t2 = {}; sha = {}
for f in glob.glob('runs/t1_e368_w*.tsv'):
    for l in open(f):
        p = l.split(); t1[p[0]] = float(p[2]); sha[p[0]] = p[1]
for f in glob.glob('runs/t2_e368_w*.tsv'):
    for l in open(f):
        p = l.split()
        if p: t2[p[0]] = float(p[2])
fails = {}
for l in open('runs/fc_summary.txt'):
    if 'salt=salt0' in l:
        p = l.split(); fails[p[0]] = int(p[-1])
rows = []
for k in t2:
    T = (t1[k] * 100 + t2[k] * 300) / 400
    rows.append((T, k))
rows.sort()
print('label  T_full(screen)  stage1  fails_salt0  cost_if_0fail')
for T, k in rows:
    print(k, f'{T:.4f}', f'{t1[k]:.3f}', fails.get(k, '?'), f'{R0 * Q2 * T:.1f}', sha[k])
