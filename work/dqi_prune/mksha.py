"""mksha.py FILE_A.kmb START END OUT.tsv : sha256 of FILE_A + one trailing INFO_TAG 'rNNNN' for NNNN in [START, END)."""
import sys
sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/work/tb_dqi')
import tickets
a = open(sys.argv[1], 'rb').read()
with open(sys.argv[4], 'a') as f:
    for n in range(int(sys.argv[2]), int(sys.argv[3])):
        lab = f'r{n:04d}'; f.write(f'{lab}\t{tickets.with_tags(a, [lab])}\n'); f.flush()
