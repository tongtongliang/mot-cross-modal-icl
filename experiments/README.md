# Experiments: 3D Circle Cross-Modal ICL & KV-Cache Interventions

This directory contains the synthetic data generator, model definitions, training scripts, frozen checkpoints, and KV-cache intervention experiments supporting [`../paper/mot_cross_modal_icl.pdf`](../paper/mot_cross_modal_icl.pdf).

## Directory Structure

- [`weights/weights.zip`](weights/weights.zip): Pretrained checkpoints across 5 seeds (`11, 29, 41, 67, 83`), pretraining schedules (`late` = mixed-length, `full` = `(16,16)` full-history), and model types (`mot` and unimodal branches).
- [`training/`](training/): Core 3D circle task (`task.py`), single-layer four-head MoT and unimodal baseline (`model.py`), pretraining (`train.py`, `all.sh`), multi-length evaluation (`evaluate.py`), and saved 2,048-episode per-seed evaluations (`reference/`).
- [`interventions/`](interventions/): 4,096-episode paired KV-cache replacement experiments for Table 1 (`cache_replay.py`, `replay/`) and representation sensitivity, composition and routing diagnostics for Section 3 and Appendix B Table 3 (`study.py`, `confirm.py`, `composition.py`, `results/`).

---

## 1. Fast Verification from Saved Outputs (NumPy only)

From the repository root:

```bash
python3 paper/verify_paper.py
```

With `numpy` installed (`pip install -r experiments/training/requirements.txt`), you can also run the full array-level consistency checks:

```bash
(cd experiments/training && python3 check.py)
python3 experiments/interventions/check.py
```

---

## 2. Re-running Evaluations and KV-Cache Interventions from Frozen Checkpoints

Requires Python 3.11+ and CPU PyTorch (`pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu`).

### A. Replay the KV-cache interventions and representation diagnostics

These scripts read `experiments/weights/weights.zip` directly without extracting:

```bash
cd experiments/interventions
export CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES=""
export TORCHINDUCTOR_CACHE_DIR="$PWD/.inductor"
python3 confirm.py
python3 cache_replay.py
python3 composition.py
python3 check.py
```

### B. Re-run Figures 3–4 and Table 2 multi-length forecast sweeps

Extract `weights.zip` inside `experiments/training/` so `experiments/training/runs/<run-name>/model.pt` exists, then evaluate:

```bash
cd experiments/training
unzip -q ../weights/weights.zip
export CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
python3 evaluate.py
python3 replay.py
python3 check.py --new --strict
```

---

## 3. Pretraining Models from Scratch

From a clean `experiments/training/` directory (without pre-extracted `runs/`):

```bash
cd experiments/training
# Single run: <motion_family> <schedule: late|full> <model: mot|A|B> <seed>
python3 train.py cycle late mot 11

# Full 90-run grid across motion families, schedules, models, and 5 seeds
bash all.sh
```

Each run trains for 3,000 AdamW steps with batch size 512 fresh episodes per step, peak learning rate `1.5e-3` (70-step warmup + cosine decay), weight decay `1e-4`, and gradient clipping at `1.0`.
