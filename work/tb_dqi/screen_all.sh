#!/bin/bash
cd /home/sajid/Work/google_quantum_ai/work/tb_dqi
while read n sha; do
  echo $n $sha
done < data/e1_label_shas.txt | xargs -P 2 -n 2 ./screen.sh
