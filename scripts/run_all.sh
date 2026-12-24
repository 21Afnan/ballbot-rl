#!/bin/bash
# Trains and tests every agent in the README, a few at a time. Finished parts are skipped,
# so it can be stopped and started again. About 30 minutes per batch of three on a laptop.
#   plain:  no pushes, always the same direction
#   robust: pushes up to 20 N, random directions, senses relative to the room
#   own:    the same, but senses relative to its own front (our final recipe)
# robust_s0 is the first pilot run, same settings, kept as it was.
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1
P=${PYTHON:-python}
COMMON="--steps 3e6 --clip 0.2 --lr 3e-4 --normalize-advantage"
{
  for seed in 0 1 2; do echo "--name plain --seed $seed"; done
  for seed in 0 1 2 3 4 5; do
    echo "--name robust --push 20 --random-goal --seed $seed"
    echo "--name own --push 20 --random-goal --own-frame --seed $seed"
  done
} | while read -r args; do
  name=$(echo "$args" | sed -E 's/--name ([a-z]+).*--seed ([0-9]).*/\1_s\2/')
  [ -f "results/models/$name/model.zip" ] || echo "$args"
done | xargs -P "${JOBS:-3}" -L 1 "$P" -m ballbot.train $COMMON

# Final numbers: 20 fresh terrains (seeds 6000+), no push and one push of 20 N and 30 N.
for name in authors plain_s{0..2} robust_s{0..5} own_s{0..5}; do
  [ "$name" = authors ] || [ -f "results/models/$name/model.zip" ] || continue
  echo "--agent $name --steps 4000"
  for push in 20 30; do echo "--agent $name --steps 2000 --push $push"; done
done | while read -r args; do
  set -- $args
  [ -f "results/raw/eval_6000/$2_real_False_perlin_${6:-0}.0_90.0_$4.csv" ] || echo "$args"
done | xargs -P "${JOBS:-3}" -L 1 "$P" -m ballbot.evaluate --episodes 20 --first-terrain 6000
"$P" -m ballbot.analysis.plots
