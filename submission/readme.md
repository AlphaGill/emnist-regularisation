# MLP Coursework 2 experiment files

This readme maps each `.npz` result file to the training run it records. The code that produced
every file is in `Coursework_1.ipynb` (section "Task 2: regularisation experiments" onwards).

## Common training settings (all runs below)

- EMNIST Balanced, 100,000 training / 15,800 validation images, inputs scaled to [0, 1].
- MLP with 3 hidden layers of 128 ReLU units and a 47-way linear output; Xavier-uniform weights, zero biases.
- Adam, learning rate 1e-4, batch size 100, 100 epochs, cross-entropy training loss.
- Random seed **111020**, reset before every run with a fresh model and fresh data loaders
  (`run_experiment` in the notebook), so all runs share the same initial weights and batch order.
- Dropout `q` is the inclusion probability: `nn.Dropout(p = 1 - q)` after each hidden linear layer.
- Weight penalties are added to the training loss and cover all weights **and** biases:
  L1 = λ1 Σ|θ|, L2 = (λ2 / 2) Σθ², naïve elastic net = L1 + L2 (no rescaling).
- Reported errors are plain cross-entropy on the original, unsmoothed labels, excluding penalties.
  Training error is measured on the full training set at the end of each epoch in evaluation mode
  (dropout off, no augmentation), following the supplied notebook.

## File contents

Each training `.npz` contains `stats`, an array of shape (101, 4): row 0 is the untrained model and
row *e* is epoch *e*, so the reported epoch-100 values are row 100. The columns are training CE,
validation CE, training accuracy and validation accuracy. The files also store the run's settings
(`config`, a JSON string) and per-epoch gradient statistics (`gradients`, `parameter_names`), which
are not used in the report.

## Runs

| File | Report location | Regularisation | Hyperparameters |
|---|---|---|---|
| `t3_dropout_keep0.7.npz` | Table 3 | Dropout | q = 0.7 |
| `t3_l1_1e-3.npz` | Table 3 | L1 penalty | λ1 = 1e-3 |
| `t3_l2_1e-3.npz` | Table 3 | L2 penalty | λ2 = 1e-3 |
| `t3_label_smoothing0.1.npz` | Table 3 | Label smoothing (training loss only) | α = 0.1 |
| `t3_elastic_net_l1_2e-05_l2_0.0005.npz` | Table 3 | Naïve elastic net | λ1 = 2e-5, λ2 = 5e-4 |
| `t4_dropout0.7_l2_0.0005.npz` | Table 4 | Dropout + L2 | q = 0.7, λ2 = 5e-4 |
| `t4_dropout0.7_l2_0.001.npz` | Table 4 | Dropout + L2 | q = 0.7, λ2 = 1e-3 |
| `t4_dropout0.7_l2_0.005.npz` | Table 4 | Dropout + L2 | q = 0.7, λ2 = 5e-3 |
| `t4_dropout0.85_l2_0.0005.npz` | Table 4 | Dropout + L2 | q = 0.85, λ2 = 5e-4 |
| `t4_dropout0.85_l2_0.001.npz` | Table 4 | Dropout + L2 | q = 0.85, λ2 = 1e-3 |
| `t4_dropout0.85_l2_0.005.npz` | Table 4 | Dropout + L2 | q = 0.85, λ2 = 5e-3 |
| `t4_dropout0.97_l2_0.0005.npz` | Table 4 (**selected model**) | Dropout + L2 | q = 0.97, λ2 = 5e-4 |
| `t4_dropout0.97_l2_0.001.npz` | Table 4 | Dropout + L2 | q = 0.97, λ2 = 1e-3 |
| `t4_dropout0.97_l2_0.005.npz` | Table 4 | Dropout + L2 | q = 0.97, λ2 = 5e-3 |
| `t4_dropout0.97_en_l1_2e-05_l2_0.0005.npz` | Table 4 | Dropout + naïve elastic net | q = 0.97, λ1 = 2e-5, λ2 = 5e-4 |
| `q5_augment_rot10_shift2.npz` | Table 5, Q5 | Data augmentation (random affine) on the unregularised baseline | rotation uniform in ±10°, sampling offset uniform in ±2 px per axis, bilinear, zero padding |

This makes 5 runs for Table 3, 10 for Table 4 and 1 for Question 5. The other Table 3 rows
(baseline, the other dropout/L1/L2 values) were supplied with the coursework and were not rerun.

`q4_test_result.npz` is not a training run. It is the single test-set evaluation of the selected
model (`t4_dropout0.97_l2_0.0005`), made after selection, and holds `model`, `test_acc` = 0.8499 and `test_ce` = 0.441.
Model weights (`*_weights.pt`) were saved locally for this evaluation and are not included.

## Re-running

Run with the course's `mlp` conda environment (Python 3.12.16, PyTorch 2.15.0, NumPy 2.3.4,
Matplotlib 3.11.1).

The notebook finds its files relative to its own folder (`DATA_DIR = ../data`, as in the supplied
notebook), so place the submitted files in the course repository layout and run the notebook from
inside `notebooks/`:

```
<repo>/
├── data/
│   ├── emnist-train.npz     # course data, not submitted
│   └── emnist-valid.npz
└── notebooks/
    ├── Coursework_1.ipynb
    └── cw2_results/
        └── *.npz            # all 17 submitted .npz files
```

`run_experiment` then loads each completed run instead of retraining it; delete a file to retrain
that run from seed 111020. The training and validation images are still read when nothing is
retrained (pixel-correlation statistic, Q5 example figure). The Q4 test cell reloads
`q4_test_result.npz` instead of using the test set again, so neither `emnist-test.npz` nor any weight
file is needed. `cw2_figures/` is created automatically. Task 1 cells (supplied results) only run
when `RUN_TASK1 = True`.
