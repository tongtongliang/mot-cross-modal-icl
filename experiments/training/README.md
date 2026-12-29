# Pretraining and Multi-Length Evaluation (`experiments/training`)

This folder contains the synthetic 3D circle task, the single-layer four-head MoT and unimodal baseline models, pretraining scripts, and multi-length evaluation scripts used in Section 2 (Figures 2–4) and Appendix B (Table 2) of [`../../paper/mot_cross_modal_icl.pdf`](../../paper/mot_cross_modal_icl.pdf).

## Files

- `task.py`: Generates 17-frame trajectories ($t = 0,\dots,16$) on $S^1 \subset \mathbb{R}^3$ with six periodic angular speeds $\omega_0,\dots,\omega_5 \sim \mathrm{Unif}[0.3, 1.5]$ and stream-specific rotating normal-bundle offsets of radius $0.3$ (referenced to query frame $t = 15$), plus constant-speed and variable-speed controls.
- `model.py`: Defines `MoT` ($101{,}126$ parameters: modality-specific input/output projections, RoPE, modality-specific $Q/K/V/O$ matrices, shared four-head causal attention, modality-specific two-layer GELU FFNs) and `Single` ($50{,}563$ parameters per stream).
- `train.py` & `all.sh`: Pretraining scripts for the `late` (mixed-length) and `full` (`(16, 16)` only) history schedules across seeds `11, 29, 41, 67, 83` (3,000 AdamW updates, batch size 512).
- `evaluate.py`: Evaluates frozen checkpoints across all $(A, B)$ history lengths on 2,048 held-out test episodes per seed.
- `replay.py`: Two-condition KV-cache counterfactual replay on 2,048 episodes.
- `check.py` & `analyze.py`: Validates the 1,130 saved forecast rows in `reference/forecasts.csv` and regenerates summary plots in `figures/`.

## Usage

Validate saved evaluations (requires `numpy`):

```bash
python3 check.py
python3 analyze.py
```

Recompute forecasts from frozen weights (extract `../weights/weights.zip` here so `runs/<name>/model.pt` exists):

```bash
unzip -q ../weights/weights.zip
python3 evaluate.py
python3 replay.py
python3 check.py --new --strict
```
