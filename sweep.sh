#!/bin/bash
cd "$(dirname "$0")"
NS="8 16 32 64 128 256 512 1024 2048 4096 8192 16384"
for s in 0 1 2; do NT=5 python3 train.py cnn $s $NS >> runs/log_cnn_s$s.txt 2>&1 & done; wait
for s in 0 1 2; do NT=5 python3 train.py mlp $s $NS >> runs/log_mlp_s$s.txt 2>&1 & done; wait
for s in 0 1; do NT=7 python3 train.py cnn $s 50000 --overlap >> runs/log_cnn50k_s$s.txt 2>&1 & done; wait
echo done > runs/SWEEP_DONE
