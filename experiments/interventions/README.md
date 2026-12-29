# KV-Cache Selectivity and Composition (`experiments/interventions`)

This folder contains the 4,096-episode counterfactual KV-cache replacement and multi-head composition scripts supporting Table 1 and Appendix B Table 3 of [`../../paper/mot_cross_modal_icl.pdf`](../../paper/mot_cross_modal_icl.pdf). All scripts load frozen checkpoints directly from [`../weights/weights.zip`](../weights/weights.zip) without modifying any model parameters.

## Files

- `cache_replay.py`: Runs the original pass and three paired KV-cache interventions at history lengths `(7, 2)` across 4,096 held-out episodes and all 5 seeds (`remapA`: redraw stream A's private map $(\phi_A, \chi_A)$; `motion`: redraw shared speed $\omega_3$ on A's frame 9; `flipB`: flip stream B's sign $\chi_B$ on B's frame 14), verifying cached-KV replacement against full forward passes (`< 2e-6` discrepancy) and writing `replay/metrics.csv` and `replay/forecasts.npz` (Table 1).
- `confirm.py` records the mean squared change in B's representation under each intervention in [`results/stages.csv`](results/stages.csv). Table 3 divides the average change from redrawing A's map by the average change from redrawing the shared turn, pooling five seeds in each mean. This ratio falls from 43.07% at attention head outputs to 0.44% at the forecast.
- `composition.py` changes the shared turn and B's twist together. At each stage it adds the two separate changes to the original activation and runs the rest of the model. The MSE is 0.00177 before the FFN, 0.00246 after the FFN but before final normalization, and 0.01545 at the 3D forecast. A joint forward pass gives 0.00171. See [`results/composition.csv`](results/composition.csv). The script also measures attention on A's frames 9 and 10 for Section 3 in [`results/lags.csv`](results/lags.csv).
- `study.py` supplies the shared dataset and model probes and runs additional head and cache diagnostics.
- `check.py`: Verifies SHA-256 hashes of the 10 six-speed MoT checkpoints in `../weights/weights.zip` and checks consistency across all saved CSVs and `.npz` arrays in `results/`.

## Usage

From this directory:

```bash
# Verify saved results and checkpoint hashes (NumPy only)
python3 check.py

# Re-run cache and representation interventions (CPU PyTorch)
export CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES=""
export TORCHINDUCTOR_CACHE_DIR="$PWD/.inductor"
python3 confirm.py
python3 cache_replay.py
python3 composition.py
python3 check.py
```
