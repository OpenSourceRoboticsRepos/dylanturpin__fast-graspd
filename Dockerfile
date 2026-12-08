# =============================================================================
# Fast-Grasp'D (ICRA 2023) -- differentiable grasp optimisation with NVIDIA Warp
# =============================================================================
# Stack (README: "tested with warp-lang==1.7.1, python 3.12"):
#   Python 3.12 (Debian bookworm slim), warp-lang 1.7.1 (ships its own NVRTC /
#   CUDA runtime; only the host NVIDIA driver is needed), trimesh, usd-core,
#   hydra-core. warp.sim (used by the script) still exists in 1.7.x; it was
#   deprecated in 1.8 and removed later -- keep the pin.
#
# The script is CUDA-only (model.finalize("cuda"), CUDA-graph capture): there is
# no CPU path. A GPU with the NVIDIA container toolkit is required.
#
# BUILD (from the repo root):
#   docker build -t osrr/dylanturpin__fast-graspd:demo .
#
# RUN the demo (optimises Allegro grasps on a few YCB objects, then evaluates
# them with docker/eval_grasps.py and prints "[demo] RESULT: PASS|FAIL"):
#   docker run --rm --gpus all --cpus=3 --name osrr_fastgraspd \
#       -v $PWD/demo_out:/out osrr/dylanturpin__fast-graspd:demo
#   Env knobs: DEMO_OBJECTS="003_cracker_box 005_tomato_soup_can ..."
#              DEMO_BATCH=8 DEMO_ITERS=15001 DEMO_ROUNDS=1
#
# Run the upstream script directly (Hydra overrides as in the README):
#   docker run --rm --gpus all --cpus=3 osrr/dylanturpin__fast-graspd:demo \
#       python scripts/collect_grasps_allegro.py collector_config.obj_name=003_cracker_box \
#       +collector_config.batch_size=4 +collector_config.num_batch_per_obj=1
# =============================================================================
FROM python:3.12-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 \
    NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Versions current when the code was published (mid 2025); requirements.txt
# only gives lower bounds.
RUN pip install \
      warp-lang==1.7.1 numpy==2.2.6 scipy==1.15.3 omegaconf==2.3.0 \
      hydra-core==1.3.2 matplotlib==3.10.3 trimesh==4.6.10 pyquaternion==0.9.9 \
      usd-core==25.5.1 rtree==1.4.0

WORKDIR /workspace/fast-graspd
COPY . /workspace/fast-graspd

# Kernel cache inside the image dir (populated on first run)
ENV WARP_CACHE_PATH=/root/.cache/warp
CMD ["bash", "docker/run_demo.sh"]
