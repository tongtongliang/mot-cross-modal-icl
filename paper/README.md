# Research Note: Cross-Modal In-Context Learning in Mixture-of-Transformers

- **Compiled PDF:** [`mot_cross_modal_icl.pdf`](mot_cross_modal_icl.pdf)
- **LaTeX Source:** [`mot_cross_modal_icl.tex`](mot_cross_modal_icl.tex)
- **Numerical Verifier:** [`verify_paper.py`](verify_paper.py)

## Building the PDF

All diagrams and plots (Figures 1–5) are drawn inline in TikZ with zero external image dependencies. To compile from this directory:

```bash
pdflatex -interaction=nonstopmode mot_cross_modal_icl.tex
pdflatex -interaction=nonstopmode mot_cross_modal_icl.tex
```

## Mapping Between Paper Results and Experiment Files

| Paper Element | Description | Code & Data Source |
| --- | --- | --- |
| Section 2, Eqs. (7)–(8) & Figure 2 | 3D circle shared dynamics + normal-bundle private offsets | [`../experiments/training/task.py`](../experiments/training/task.py), [`model.py`](../experiments/training/model.py) |
| Figures 3–4 & Appendix B Table 2 | Forecast MSE across history lengths, schedules, and unimodal/constant-speed controls (2,048 test episodes x 5 seeds) | [`../experiments/training/evaluate.py`](../experiments/training/evaluate.py), [`reference/forecasts.csv`](../experiments/training/reference/forecasts.csv) |
| Table 1 | Paired KV-cache replacements on `(7, 2)` histories (4,096 test episodes x 5 seeds) | [`../experiments/interventions/cache_replay.py`](../experiments/interventions/cache_replay.py), [`replay/metrics.csv`](../experiments/interventions/replay/metrics.csv) |
| Section 3 & Appendix B Table 3 | Attention routing and composition before the FFN, after it, and at the final forecast | [`../experiments/interventions/composition.py`](../experiments/interventions/composition.py), [`results/composition.csv`](../experiments/interventions/results/composition.csv), [`results/lags.csv`](../experiments/interventions/results/lags.csv) |
| Section 2 & Appendix B Table 3 | Sensitivity to A's map relative to the shared turn at four stages | [`confirm.py`](../experiments/interventions/confirm.py), [`results/stages.csv`](../experiments/interventions/results/stages.csv) |

Run `python3 verify_paper.py` to check the saved results against the plotted data, table values and routing percentages, and verify the ten six-speed MoT checkpoint hashes.
