# CLAUDE.md

## What this is
Fast-Grasp'D (Turpin et al., ICRA 2023): multi-finger grasp synthesis by gradient
descent through a differentiable contact simulation written in NVIDIA Warp. This
public repo is a compact re-release (2025, warp-lang 1.7.1) containing only the
grasp optimiser for the **Allegro right hand** on YCB meshes. Not included: the
Barrett/Shadow pipelines, the Grasp'D-1M dataset, scene rendering (Omniverse
Replicator), the evaluation metrics (CA/IV/eps/Vol/SD) and the DDGC network.

## Layout
- `scripts/collect_grasps_allegro.py` - the whole method (Hydra entry point).
  Builds `NUM_BATCH` Allegro hands from `allegro_right_resampled_contacts.urdf`
  (hand surface sampled as contact points), samples approach poses 15 cm off the
  object surface, captures one CUDA graph (reset -> FK -> `contact_step_kernel`
  -> `compute_total_loss` -> `tape.backward`) and replays it `num_iters` times
  with an SGD step (`apply_grad_step`). Contact uses a Phong-smoothed projection
  onto the object mesh, PBD-style position correction, leaky max gradient
  (r=0.1), padding annealed 6 cm -> 0 over the first 8000 iterations, and
  `num_dirs`=7 perturbation directions (0, +-x, +-y, +-z) for the stability loss.
- `conf/collect_grasps/config.yaml` + `collector_config/barrett_ycb.yaml`
  (despite the name: obj_set=ycb, hand_name=allegro). Keys not in the yaml must
  be added with `+collector_config.key=value` (Hydra struct mode); the script
  reads them with `getattr(..., default)`.
- `assets/ycb/*.obj` (1000-face YCB meshes, metres), `assets/grippers/...`.
- Outputs: `<output_dir>/allegro_ycb/<obj>/<uuid>.npy` (23-dof joint_q: xyz,
  quat xyzw, 16 finger joints) and `<uuid>.usd` (+ `_opt_traj.usd`).

## Build / run (Docker)
```
docker build -t osrr/dylanturpin__fast-graspd:demo .
docker run --rm --gpus all --cpus=3 --name osrr_fastgraspd -v $PWD/demo_out:/out \
    osrr/dylanturpin__fast-graspd:demo           # docker/run_demo.sh
```
- `docker/run_demo.sh`: runs the upstream script per object (default 5 YCB
  objects, batch 16, 15001 iters, opt-traj USD off), times the optimisation,
  then runs `docker/eval_grasps.py` and prints `[demo] RESULT: PASS|FAIL`.
- `docker/eval_grasps.py`: replication-side approximate metrics (contact area,
  intersection volume, Ferrari-Canny epsilon, GWS volume at 5 mm), not from
  the authors. SD (simulated displacement) is not implemented.
- GPU only (`model.finalize("cuda")`, CUDA graph capture). First run JIT-compiles
  Warp kernels (~35 s); mount a volume on `/root/.cache/warp` to keep them.
- The harmless "Warp CUDA error: Failed to get driver entry point
  'cuDeviceGetUuid'" lines come from warp 1.7.1 on a newer driver (13.x).

## Gotchas
- `stats["hand_q"]` is `num_iters x batch x (batch*23)` float64: memory grows
  with batch^2 (batch 32 -> ~2.8 GB host RAM).
- Every iteration syncs (`loss.numpy()`, `joint_q.numpy()`), so the CUDA graph
  is launch/sync bound.
- No NaN guard per batch element: a single NaN drops the whole batch.
