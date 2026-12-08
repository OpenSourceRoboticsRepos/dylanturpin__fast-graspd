#!/usr/bin/env bash
# Fast-Grasp'D headless demo: optimise Allegro grasps on a few YCB objects with
# the upstream script (full 15001-iteration schedule), then score them with
# docker/eval_grasps.py and print "[demo] RESULT: PASS|FAIL".
#
# Env: DEMO_OBJECTS (space separated YCB names), DEMO_BATCH (grasps optimised in
# parallel per object, default 16), DEMO_ITERS (default 15001 = upstream),
# DEMO_ROUNDS (num_batch_per_obj, default 1), DEMO_OUT (default /out).
set -uo pipefail
cd /workspace/fast-graspd
OBJS=${DEMO_OBJECTS:-"002_master_chef_can 003_cracker_box 006_mustard_bottle 011_banana 061_foam_brick"}
BATCH=${DEMO_BATCH:-16}
ITERS=${DEMO_ITERS:-15001}
ROUNDS=${DEMO_ROUNDS:-1}
OUT=${DEMO_OUT:-/out}
mkdir -p "$OUT"
rm -rf "$OUT/allegro_ycb"
echo "[demo] objects: $OBJS | batch $BATCH | iters $ITERS | rounds $ROUNDS"
fail=0
for o in $OBJS; do
  echo "[demo] === $o ==="
  log="$OUT/$o.log"
  python scripts/collect_grasps_allegro.py \
      collector_config.obj_name="$o" \
      +collector_config.batch_size="$BATCH" \
      +collector_config.num_iters="$ITERS" \
      +collector_config.num_batch_per_obj="$ROUNDS" \
      +collector_config.render_opt_traj=false \
      +collector_config.output_dir="$OUT" 2>&1 \
    | while IFS= read -r line; do printf '%.3f %s\n' "$(date +%s.%N)" "$line"; done > "$log"
  rc=${PIPESTATUS[0]}
  grep -E "\[Iter (    0|15000)\]" "$log" | cut -d' ' -f2- | sed 's/^/[demo]   /'
  t0=$(grep -m1 "\[Iter     0\]" "$log" | cut -d' ' -f1)
  t1=$(grep "Saved the USD" "$log" | head -1 | cut -d' ' -f1)
  n=$(ls "$OUT/allegro_ycb/$o"/*.npy 2>/dev/null | wc -l)
  if [ -n "$t0" ] && [ -n "$t1" ]; then
    python -c "t=$t1-$t0; print(f'[demo]   optimisation wall time {t:.1f} s for $BATCH x $ROUNDS grasps -> {t/($BATCH*$ROUNDS):.2f} s/grasp amortised')"
  fi
  echo "[demo]   exit=$rc grasps saved=$n"
  if [ "$rc" != 0 ] || [ "$n" -lt "$((BATCH*ROUNDS))" ]; then fail=1; tail -5 "$log"; fi
done
echo "[demo] evaluating (threshold 5 mm) ..."
python docker/eval_grasps.py "$OUT/allegro_ycb" --json "$OUT/metrics.json" 2>&1 | grep -v "CUDA error"
python - "$OUT/metrics.json" "$fail" <<'EOF'
import json, sys
s = json.load(open(sys.argv[1]))["summary"]["all"]
ok = sys.argv[2] == "0" and s["force_closure_frac"] >= 0.5 and s["links_in_contact"] >= 3
print(f"[demo] {s['n']} grasps, force-closure {s['force_closure_frac']*100:.0f}%, mean links in contact {s['links_in_contact']:.1f}")
print("[demo] RESULT:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
EOF
