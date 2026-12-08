---
venue: ICRA
year: 2023
repo: dylanturpin__fast-graspd
url: https://github.com/dylanturpin/fast-graspd
commit: 160b6b8
paper: "Fast-Grasp'D: Dexterous Multi-finger Grasp Generation Through Differentiable Simulation"
languages: Python
ros: none
upstream_docker: none
replication_files: CLAUDE.md, Dockerfile, docker/run_demo.sh, docker/eval_grasps.py
base_image: python:3.12-slim-bookworm
gpu_required: "yes"
data: bundled (YCB meshes and Allegro URDF in assets/)
demo: Optimises 16 Allegro grasps on each of 5 YCB objects (full 15001-iteration schedule) on the GPU, then scores them with replication-side contact/penetration/epsilon metrics
run_command: docker build -t osrr/dylanturpin__fast-graspd:demo . && docker run --rm --gpus all --cpus=3 --name osrr_fastgraspd -v $PWD/demo_out:/out osrr/dylanturpin__fast-graspd:demo
result: partial
result_detail: "80/80 grasps optimised (2.0-2.8 s/grasp amortised at batch 16 on an RTX 3090), 99% force closure, eps 0.30 (top10) vs 0.18 in the paper, but intersection volume 34.7 cm3 vs 5.62 cm3 (6x); the paper's evaluation code, the SD metric, the GraspIt! baseline and Barrett/Shadow hands are not released"
fixes: pinned the unpinned requirements to mid-2025 versions; new config keys passed as +collector_config.* (Hydra struct mode); wrote a metric script because the repo has no evaluation code
image_size: 1.0 GB
build_minutes: 1
work_minutes: 30
date: "2026-12-08"
---

## Summary
Fast-Grasp'D finds multi-finger grasps by running gradient descent through a differentiable contact simulation written in NVIDIA Warp. The public repository is a compact re-release from 2025 (warp-lang 1.7.1). It contains only the grasp optimiser for the Allegro right hand on YCB meshes, in one script. It builds and runs in a slim Python 3.12 image with the GPU.

The demo optimised 16 grasps on each of 5 YCB objects, 80 in total, with the full upstream schedule of 15001 iterations. Every run finished without NaNs. Each object took 32-45 s, which is 2.0-2.8 s per grasp amortised. The paper reports about 1 s per grasp at batch 32 on an A100, so the speed is in the same range.

The repository has no evaluation code, so I wrote approximate versions of the Table II metrics in `docker/eval_grasps.py`. With those metrics:
- the grasps are contact-rich and stable: 99% are in force closure, and the epsilon metric is above the paper's;
- the hand sinks 5-9 mm into the object, and the intersection volume is about 6 times the paper's figure.

The following cannot be checked from this release:
- the simulated displacement (SD) metric;
- the GraspIt! and MultiDex baselines;
- the Barrett and Shadow hands;
- the dataset and the DDGC retraining (Table III, out of scope because it is training).

For these reasons the result is **partial**.

## Repository
- `scripts/collect_grasps_allegro.py` is a Hydra entry point that contains the whole method:
  - It builds the Allegro hand from `allegro_right_resampled_contacts.urdf`, using vertices of the hand surface as contact points.
  - It samples approach poses 15 cm off the object surface.
  - It captures one CUDA graph: forward kinematics, then a Phong-SDF contact step with position-based correction (PBD) and a leaky-max gradient, then the loss (stability over 7 perturbation directions, joint range, joint limits, hand-object penetration), then `tape.backward`. The graph is replayed with an SGD step.
  - The padding around the object is annealed from 6 cm to 0 over the first 8000 iterations.
- `conf/collect_grasps/...` holds the Hydra config: the object and hand; everything else uses defaults in the script.
- `assets/` holds 1000-face YCB `.obj` meshes (in metres) and the Allegro, Barrett and Shadow URDFs. Only Allegro is supported.
- The README lists "Set tested default configuration values" as a TODO, so the defaults are untuned.

## Steps
1. Read the README, the config and the script. The script is CUDA-only (`model.finalize("cuda")` and CUDA graph capture), so there is no CPU path. It has no evaluation code and no dataset.
2. Wrote the `Dockerfile`:
   - base image `python:3.12-slim-bookworm`;
   - `warp-lang==1.7.1` as the README says, which ships its own NVRTC and CUDA runtime;
   - the other requirements are only lower bounds, so I pinned them to mid-2025 releases: numpy 2.2.6, scipy 1.15.3, hydra-core 1.3.2, trimesh 4.6.10, usd-core 25.5.1, plus rtree for trimesh proximity queries.

   The build took about 1 minute and the image is 1.0 GB.
3. Smoke test: `003_cracker_box`, batch 4, 3001 iterations. It ran: the first Warp kernel compile takes about 35 s and is cached in a volume, and 4 `.npy` and `.usd` files were written.
   - Config keys that are not in the yaml must be passed as `+collector_config.key=...` because Hydra runs in struct mode.
   - warp 1.7.1 prints `Warp CUDA error: Failed to get driver entry point 'cuDeviceGetUuid'` on driver 595 / CUDA 13.2. It is harmless: the cuda:0 device is used normally.
   - With only 3001 iterations the hand stays about 2.8 cm from the object, because the padding is still large. The full schedule is needed.
4. Full schedule, batch 16, cracker box: 70 s wall time, GPU peak 61 C and about 240 W.
5. Wrote `docker/eval_grasps.py`:
   - It poses the display URDF with `warp.sim.eval_fk` on the CPU, from the saved joint vector, which is the same kinematics the upstream USD renderer uses.
   - It computes the following at a 5 mm threshold, as in Table II:
     - **CA**: area of the object surface within 5 mm of the hand or inside it, from 20k area-weighted samples;
     - **IV**: object-interior 2 mm voxels that fall inside the hand links, approximated by their convex hulls;
     - **eps** and **Vol**: Ferrari-Canny L1 epsilon and the 6-D volume of the wrench space hull, from up to 150 contact samples, with mu=0.5, 8-edge friction cones, and torques divided by the object's maximum radius.
     - SD is not implemented because it needs the authors' physics evaluation.

   A sanity plot of hand vertices against the object (in the scratch directory) shows sensible grasps: the palm is on a face and the fingers wrap the edges. 7-8% of hand vertices are inside the object, at most 8-9 mm deep.
6. Wrote `docker/run_demo.sh`, the default command. It runs 5 watertight YCB objects at batch 16 and 15001 iterations, with trajectory USD export off. It timestamps the log to time the optimisation, runs the evaluation, and prints PASS if every run saved its grasps, at least 50% are in force closure and at least 3 links are in contact on average.
7. Full demo: 12 minutes of wall time, of which about 3.5 minutes is GPU optimisation and about 8.5 minutes is single-threaded CPU evaluation. The GPU stayed at 63 C or below. Host load average was about 1.0.

**GPU reductions** compared with the paper's dataset generation: 5 objects instead of all of YCB and EGAD, 16 grasps per object (batch 16, 1 round) instead of the default 64 rounds of batch 4, and one GPU process at a time. The iteration count was not reduced.

## Result
```
[demo] === 002_master_chef_can ===  optimisation wall time 34.8 s for 16 x 1 grasps -> 2.18 s/grasp amortised
[demo] === 003_cracker_box ===      optimisation wall time 32.3 s for 16 x 1 grasps -> 2.02 s/grasp amortised
[demo] === 006_mustard_bottle ===   optimisation wall time 38.1 s for 16 x 1 grasps -> 2.38 s/grasp amortised
[demo] === 011_banana ===           optimisation wall time 45.1 s for 16 x 1 grasps -> 2.82 s/grasp amortised
[demo] === 061_foam_brick ===       optimisation wall time 36.0 s for 16 x 1 grasps -> 2.25 s/grasp amortised
[eval] 002_master_chef_can n= 16 | all: CA 188.44 IV 28.57 eps 0.274 Vol 1.26 FC 100.0% links 19.9 | top10: CA 189.01 IV 29.25 eps 0.288 Vol 1.41
[eval] 003_cracker_box     n= 16 | all: CA 226.22 IV 24.06 eps 0.175 Vol 0.42 FC  93.8% links 19.9 | top10: CA 227.03 IV 24.89 eps 0.216 Vol 0.45
[eval] 006_mustard_bottle  n= 16 | all: CA 163.70 IV 23.07 eps 0.235 Vol 0.54 FC 100.0% links 18.9 | top10: CA 180.15 IV 24.22 eps 0.259 Vol 0.57
[eval] 011_banana          n= 16 | all: CA 114.28 IV 27.41 eps 0.197 Vol 0.66 FC 100.0% links 15.9 | top10: CA 120.80 IV 32.44 eps 0.216 Vol 0.80
[eval] 061_foam_brick      n= 16 | all: CA 120.54 IV 54.76 eps 0.431 Vol 1.65 FC 100.0% links 12.8 | top10: CA 136.26 IV 62.54 eps 0.500 Vol 1.92
[eval] MEAN all    n= 80: CA 162.64 cm2  IV 31.58 cm3  eps 0.262  Vol 0.90  force-closure 98.8%  links-in-contact 17.5
[eval] MEAN top10  n= 50: CA 170.65 cm2  IV 34.67 cm3  eps 0.296  Vol 1.03  force-closure 100.0%  links-in-contact 17.9
[eval] paper Table II (YCB, Allegro, Ours, top10): CA 49.17 cm2  IV 5.62 cm3  eps 0.18  Vol 3.42  SD 1.66 cm
[demo] 80 grasps, force-closure 99%, mean links in contact 17.5
[demo] RESULT: PASS
```

Comparison with the paper (YCB, Allegro, top 10 ranked by epsilon). The replication values come from my own approximate metrics, not the authors' code:

| metric | replication | paper, Fast-Grasp'D | paper, GraspIt! | paper, MultiDex |
|---|---|---|---|---|
| CA (cm²) | 170.7 | 49.17 | 12.37 | 21.16 |
| IV (cm³), lower is better | **34.7** | 5.62 | 1.80 | 6.61 |
| eps | 0.30 | 0.18 | 0.15 | 0.18 |
| Vol | 1.03 | 3.42 | 1.80 | 2.19 |
| SD (cm) | not computed | 1.66 | 2.01 | 1.93 |
| time per grasp | 2.0-2.8 s (batch 16, RTX 3090) | ~1 s (batch 32, A100) | ~20 s | - |

- **Speed**: in line with the paper's claim of about 10x faster than GraspIt!. It is not compared like for like: different GPU and batch size, and the upstream loop synchronises with the host on every iteration.
- **Contact and stability**: CA and eps are above the paper's values, so the grasps are contact-rich and nearly all in force closure. Part of the large CA comes from penetration, because points inside the hand count as contact.
- **Penetration**: IV is 6 times the paper's Fast-Grasp'D figure and about 19 times GraspIt!'s.
  - The hand-object penalty only fires below -1 cm (`if d < -0.01`).
  - The hand is represented by sparse contact vertices.
  - The defaults are untuned (README TODO).
  - The foam brick, the smallest object, is the worst case: its loss stays high (penetration term about 1.6) and IV is 55 cm³.
- **Vol**: depends on wrench normalisation, which the paper does not specify, so it is not comparable.

## How to reproduce
```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/dylanturpin__fast-graspd.git
cd dylanturpin__fast-graspd
docker build -t osrr/dylanturpin__fast-graspd:demo .
mkdir -p demo_out warpcache
docker run --rm --gpus all --cpus=3 --name osrr_fastgraspd \
    -v $PWD/warpcache:/root/.cache/warp -v $PWD/demo_out:/out osrr/dylanturpin__fast-graspd:demo
# options: -e DEMO_OBJECTS="003_cracker_box 025_mug" -e DEMO_BATCH=8 -e DEMO_ROUNDS=2
# upstream script directly:
docker run --rm --gpus all --cpus=3 osrr/dylanturpin__fast-graspd:demo \
    python scripts/collect_grasps_allegro.py collector_config.obj_name=003_cracker_box \
    +collector_config.batch_size=4 +collector_config.num_batch_per_obj=1
```
Outputs go to `demo_out/allegro_ycb/<obj>/` (`<uuid>.npy` with the 23-dof joint vector and `<uuid>.usd` with the final grasp), plus `demo_out/metrics.json` and one log per object.

## Limitations / notes
- The run needs an NVIDIA GPU; there is no CPU path in the method. The evaluation script runs on the CPU.
- Not released, so not reproduced:
  - the paper's evaluation code (CA, IV, eps, Vol, SD);
  - the GraspIt! and MultiDex baselines;
  - the Barrett and Shadow hands;
  - the EGAD objects;
  - Grasp'D-1M and the Omniverse Replicator rendering;
  - the DDGC retraining in Table III, which is NN training and out of scope.

  GraspIt! is open source, but it would need a separate ROS/Qt setup and grasp transfer, which is beyond the time box. Baseline numbers are quoted from the paper.
- The metrics are my approximations: the hand links are treated as convex hulls, and the contact threshold, friction coefficient and torque scaling are my choices. Treat them as indicative only. The mismatch in intersection volume is large enough to be unlikely to come from the metric definitions alone.
- Objects with non-watertight meshes (005, 010, 025, 052) were left out of the default demo because the IV/inside tests need watertight meshes. The optimiser itself runs on them.
- In memory, `stats["hand_q"]` grows with batch² (num_iters x batch x batch·23 float64): batch 32 needs about 2.8 GB of host RAM.
- Warp 1.7.1 prints harmless `cuDeviceGetUuid` driver-entry-point errors on driver 595.
