# Cross-modal in-context learning in Mixture-of-Transformers

[Read the eight-page note](paper/mot_cross_modal_icl.pdf) · [Download the project](https://github.com/tongtongliang/mot-cross-modal-icl/archive/refs/heads/main.zip) · [Reproduce the experiments](experiments/README.md)

Two sensors observe the same motion through different observation maps. A has been recording for some time. B joins late and must predict its own next reading. **B can borrow A’s experience of how the system moves while using its own short history to learn how that motion looks to B.**

## One more frame from A

In the circle experiment, the angular increments repeat every six steps. B sees frames 14 and 15 and predicts frame 16. A frozen MoT, pretrained on mixed history lengths, sees both histories.

| A sees | B sees | B’s forecast MSE |
| --- | --- | ---: |
| 10–15 | 14–15 | 0.04560 |
| **9–15** | **14–15** | **0.00174** |

The extra frame completes turn 9 → 10, which uses the same angular increment as turn 15 → 16. Error falls by **96%** on average across five seeds.

**Try it offline.** Unzip the project and open [explore.html](explore.html) in a browser. Change A’s history and inspect the three cache interventions. The page uses saved test results and runs locally without a server.

<details>
<summary><strong>What does B use from the KV cache?</strong></summary>

We keep B’s current reading fixed, change one factor and replace the affected cache entries. Both forecasts are scored against B’s correct next reading after the change.

| Factor changed | Original forecast MSE | Updated forecast MSE |
| --- | ---: | ---: |
| A’s observation map | 0.00171 | 0.00170 |
| Shared turn | 0.08763 | 0.00172 |
| B’s observation map | 0.06594 | 0.00171 |

B’s forecast follows the motion recorded by A and B’s own observation map. It changes little when only A’s map changes. [Intervention data](experiments/interventions/replay/metrics.csv)

</details>

<details>
<summary><strong>How does shared geometry reduce B’s sample requirement?</strong></summary>

Cross-view averaging over paired pretraining episodes provides a way to calibrate the two sensors. In the theoretical construction, projecting both ends of a transition onto the common manifold recovers the same example of the dynamics in either sensor.

Theorem 1 constructs a fixed MoT that uses A’s transitions to score candidate dynamics and B’s observations to score candidate observation maps. Theorem 2 shows that, for independent transitions, the contribution of dynamics complexity to the error bound scales with A’s sample count. B’s own sample count still governs the cost of learning its observation map. See pages 5–7.

</details>

## Verify and reproduce

From the repository root, check the reported numbers and the ten MoT checkpoint hashes used in the intervention study with Python 3.11+ and the standard library.

```sh
python3 paper/verify_paper.py
```

- [Paper sources and figure guide](paper/README.md)
- [Forecast data](experiments/training/reference/forecasts.csv) and [training scripts](experiments/training/)
- [Frozen checkpoints](experiments/weights/weights.zip) and [KV-cache experiments](experiments/interventions/)
- Regenerate the offline page from the two CSV files with `python3 build_explorer.py`.

Tongtong Liang
