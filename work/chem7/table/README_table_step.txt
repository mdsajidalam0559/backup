Table step (ThemBones chem_t10_pfin.sh, paths rewired in pfin.sh). Reproduction input: src_from_allc.npz
(two-body words / W / U / tree_edges of tbtable/all_c.npz; same decoded vectors as their t11_r10ag2ca_src.npz up to
row signs, but W already refit, so the numbers are comparable, not identical). Command:
  QCC_DATA=/home/sajid/Work/google_quantum_ai/data SRC=src_from_allc.npz D=repro REL=../tbtable/rel.txt \
  RELG=../tbtable/rel_used_g.txt OBT=22 OBW=5 OBF=3 T7ARGS="--rounds 2" bash pfin.sh
Expect (their t7.log/fin.log): provisional error_1 ~95.6 mHa, round-2 one-body rows error_1 ~22.6, final refit
error_1/error_2 <= 20.0, lambda_eff ~46.93-46.95, then all_c.npz with carriers exact and 0 broken relations.
