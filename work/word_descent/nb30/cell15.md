## Credits and thanks

Most of the circuits here are other people's published work. We re-solve ten of the fifteen chemistry loaders, rebuild four more
for the changed words, and rewrite eight gates of the DQI (five more rewrites are other people's).
Thank you all.

- **Syed Asad Ali** (`syed3000/vqcc-own-circuit-portfolio`, Apache-2.0) built the original inverse-square-root and DQI
  generator lines that both circuits come from. The NOTICE of that portfolio requires us to say so first.
  - **rithvikredrouthu / team "Shut up and Calculate"**: the invsqrt parent `d2148a7c` (37 qubits).
  - **tonylica (Tony Li)**: the DQI decoder `4b572141` (900 qubits), from "Quantum AI 32.85306 Ready", which this notebook
    rewrites in thirteen places. It builds on team ThemBones' decoder and on Atakan Aldemir, SomeJoint and James Day (jday96314).
- **maoxin123**: **the invsqrt of this version, `75e43352`** (37 qubits, 60,774.11), from "QCC 33.287 | 37-qubit invsqrt at
  60,774" (their version 5, 2026-11-27), used unchanged and embedded here (it is also in that notebook's output).
- **logiclab**: **the DQI of this version, `b183c793`**: three more `CCX → CX` rewrites at positions 13 to 15 of the 17-bit zero test.
  evgendvorkin's V81 and zhuangbility's "VQCC V22 refit b183" used it before us and showed its public score.
- **zhuangbility**: **the chemistry weights of this version start from zhuangbility's refit of our version 22 weights**
  (λ_eff 46.914303551, "VQCC V22 refit b183", 2026-11-26 03:19 UTC); we refit it further.
- **manwithacat (James Barlow)**: the `dfthc-refit` tool (vqcc-tools, Apache-2.0) and its column-rotation gauge step, which we
  re-implemented to check this table (it finds no gain here).
- **evgendvorkin**: the DQI rewrite `CCZ q103 q54 q163` → `CZ q103 q54` (DQI `1e6787a0`), from "Google Quantum AI |
  Deep EDA with Analogies". The chemistry weights of our versions 18 to 22 start from evgendvorkin's public refit
  (λ_eff 46.914320963).
- **ozertuu (Ertuğrul Özer)**: the DQI rewrite that deletes `CCZ q63 q507 q204 if b49140` (DQI `141f02ac`), from
  "Google Quantum AI VQCC 33.170350", and the first public `CCX q210 q83 q103` → `CX q210 q103` (DQI `862ae48f`). The chemistry weights of our versions 15 to 17 start from ozertuu's refit (λ_eff 46.914532, output of
  `ozertuu/google-quantum-ai-vqcc-33-17067-sota-apex`, 2026-11-24 15:06 UTC). Also the new words and loaders
  of our version 10, and the public table `fc4b4c01`.
- **maoxin123**: the chemistry of this version. Words and the table `ec85d969`, and the 15 loaders (3,357 Toffolis per
  pass), from "QCC 33.17 | 3,357-Toffoli chemistry loaders", version 4 (2026-11-24 11:50 UTC; the same notebook now holds
  their version 5). Loader 0 is used
  unchanged, and all words except the dead ones. Our loaders follow their layout (82 cached features, 4-bit low split, special columns 7 and 14, tail products,
  measured uncomputation); only the choice of the products is ours. maoxin123's short note on the method (matroid parity,
  FWHT) pointed us to the right kind of search. Up to version 27 we took these files from that notebook's output; since version 28 loaders 0 to 12 come from
  prvsiyan's output, loaders 13 and 14 are embedded, and the table is rebuilt from prvsiyan's table (see the setup cell).
- **prvsiyan**, **leotang09 (Leo Tang)**: the tables that our versions 8 to 13 refitted. prvsiyan's output also carries maoxin123's version-4
  loaders 0 to 12 and the table `d7a3f5ac` from which this notebook rebuilds `ec85d969`. The invsqrt of our versions 18 to 27 was
  prvsiyan's variant `6b592145` (two neighbouring SWAPs of `bb676b95` exchanged).
- **varianceofx**: the three-T phase edit that turns `d2148a7c` into `bb676b95`, from "VQCC Three T Phase Compiler".
- **manwithacat (James Barlow)**, **mizeroluckygall**, **alexchilton**, **areebbb**, **asteriospanoras**, **lucifer19**,
  **arsen123** and others: their public sets, ledgers and salt studies.
- **The table design and the words**: team ThemBones (Danish Ali), Almond Labs, Lera / marculera and everyone named in
  their NOTICE files.
- **Google Quantum AI**: kickmix, the official verifiers and the tasks.

Our earlier versions are in this notebook's version history:
- DQI swap collapse, −24 Toffolis;
- the port of manwithacat's 19-Toffoli GF(2⁶) inverse, −9;
- loader and table exchanges;
- the dead-word chain DP, LB 33.10186;
- the 3,375-T loaders with a tightened table, LB 33.13517;
- the 3,372-T loaders with a refit of Leo's first table, LB 33.13877;
- varianceofx's 3-T phase fold with a refit of Leo's newest table, LB 33.14394;
- maoxin123's 3,357-T loaders with prvsiyan's table, refit by us, LB 33.17029;
- our DQI zero-test cuts at positions 17 to 24, with evgendvorkin's and ozertuu's rewrites, LB 33.17067 (version 12; versions
  13 to 22 keep that DQI);
- eight shorter loaders on maoxin123's earlier words, LB 33.18910 (version 13);
- ten shorter loaders on maoxin123's newest words, LB 33.19287 (version 14; its title said 33.19288, one unit too high in the last digit);
- a ninth mixed function on the same ancillas and three corrections per column, T 13,168, LB 33.21010 (version 15);
- the same loaders with weights refitted by many short restarts, LB 33.21011 (version 16);
- a loader 14 with 205 Toffolis, T 13,166, LB 33.21179 (version 17);
- dead words in eight loaders, T 13,130, LB 33.24213 (version 18);
- more dead words (loaders 2, 8, 12 and 13), T 13,120, LB 33.25057 (version 19);
- a shorter loader 14, T 13,118, LB 33.25226 (version 20);
- shorter loaders 10 and 12, T 13,114, LB 33.25564 (version 21);
- a shorter loader 2 and loaders 3 and 4 solved again with other special columns, T 13,112, LB 33.25733 (version 22);
- weights refitted from zhuangbility's table and logiclab's DQI `b183c793`, LB 33.25737 (versions 23 and 24, the same files);
- the same circuits, weights refitted further and error margin 4e-11, LB 33.25737 (version 25);
- the same circuits, weights from many small restarts, LB 33.25737 (version 26);
- loader 4 with one tail product fewer (a special column with two corrections), T 13,110, LB 33.25906 (version 27);
- the same chemistry and DQI with maoxin123's new invsqrt `75e43352`, LB 33.28705 (version 28);
- loader 14 with one tail product fewer (both special columns with two corrections), T 13,108, LB 33.28874 (version 29);
- new values for 257 live words of batches 9 and 10 (word descent, refit), loaders 9, 10 and 11 solved again, λ_eff 46.912987395, LB 33.28904 (version 30).

Licence of this notebook, of `dqiscan`, of our loaders and of our rewrites: Apache-2.0. Each upstream file keeps its authors' terms.