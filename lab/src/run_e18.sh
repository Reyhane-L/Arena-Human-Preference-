#!/bin/sh
for s in 0 1; do for a in A0 A1 A2 A3 A4; do
  [ -f results/oof_e18_${a}_seed${s}.npz ] || python3 e18_dat.py $a $s
done; done
