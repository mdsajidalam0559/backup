#!/bin/bash
cd /home/sajid/Work/google_quantum_ai/work/dqi_prune
../../bin/kmpy tscreen.py runs/e368_red.kmb runs/sha_s2.tsv runs/t2_e368_w$1.tsv --worker $1 --nworkers $2 --start 100 --batches 400 >> runs/s2worker_$1.log 2>&1
