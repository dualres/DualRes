# Experiment commands and aggregation

Select each benchmark job from `configs/experiments.json`. Use the train and
evaluate commands in the README with the listed manifest, method and seed.

| Study | Data configuration | Seeds | Methods |
|---|---|---|---|
| Primary comparison | Six bearing tasks and MCC5 3 x 4 | 41-45 | Ten neural methods |
| Classical primary comparison | Same seven tasks | 41 | Spectral-SVM |
| MiniRocket primary repetitions | Same seven tasks | 41-45 | MiniRocket |
| MCC5 label-budget comparison (Figure 7) | Seven MCC5 manifests | 41-45 | Ten neural methods and MiniRocket |
| Classical MCC5 label-budget comparison | Seven MCC5 manifests | 41 | Spectral-SVM |
| Expanded MCC5 comparison | 3 x 4 and 6 x 4 manifests | 41-45 | Ten neural methods and MiniRocket |
| Fixed-duration allocation | 1 x 12, 3 x 4 and 6 x 2 | 41-45 | DualRes, MSCResNet |
| Temporal comparison | Primary configuration | 41-45 | DualRes, same-STFT Mamba |
| Component ablations | Primary configuration | 41-45 | Full, short only, long only, no rotation, no jitter |
| PHM2009 pilot | PHM2009 manifest | 41-45 | DualRes, MambaSL, MiniRocket |

Spectral-SVM is deterministic for the specified implementation.
Figure 7 uses seeds 41-45 for each neural method and MiniRocket at all seven
budgets. Average both predefined folds within each seed, then average the five
seed scores. Spectral-SVM uses one deterministic run per fold.

Neural training uses cross-entropy, Adam, initial learning rate 0.0005,
decay 0.99 and microbatches of four. Gradients are weighted by sample count and
accumulated over all training windows before each optimizer update. Bearing
tasks use 100 updates. MCC5 and PHM2009 use 300. The final checkpoint supplies
the benchmark prediction. The added diagnosis models and controlled comparisons
evaluate four windows per inference batch.

MiniRocket uses 9,996 convolutional features, training-data centering and unit-L2
feature scaling, followed by RidgeClassifierCV. Its ten alphas span 0.001-1000.
Recording predictions average window decision scores. Neural methods average
window softmax scores. Spectral-SVM averages softmax-normalized decision margins.

Macro-F1 averages all declared classes with `zero_division=0`. Accuracy is the
fraction of correctly classified recordings. First average the two folds for
each seed. Then calculate the mean and sample standard deviation across seeds.

```bash
dualres-aggregate --input-root outputs --output outputs/summary.json
```

The aggregation command also reports paired full-minus-control macro-F1 effects.
Duplicate manifest/method/seed results cause an error.

## Fixed-duration recording allocation

Figure 4(c) uses twelve non-overlapping windows per class in each configuration.
The manifests are `configs/allocations/mcc5_r1_w12.json`,
`configs/manifests/mcc5_r3_w4.json` and `configs/allocations/mcc5_r6_w2.json`.
They preserve the nested recording order, both evaluation folds and the 15-second
start used in the MCC5 benchmark. Each configuration supplies 6.144 seconds/class.
The job list specifies DualRes and MSCResNet at seeds 41-45.

Use the common train and evaluate commands, for example:

```bash
dualres-benchmark train --method mscresnet \
  --manifest configs/allocations/mcc5_r1_w12.json \
  --data-root /data/prepared --output outputs/mscresnet_r1_w12_41 \
  --seed 41 --device cuda:0
dualres-benchmark evaluate --method mscresnet \
  --manifest configs/allocations/mcc5_r1_w12.json \
  --data-root /data/prepared --output outputs/mscresnet_r1_w12_41 --device cuda:0
```

## Source-validation duration pilot (Appendix G.2)

`configs/diagnostics/duration_pilot.json` contains the original source-only pilot.
Each fold uses five source recordings per class for training and one for validation.
M1 holds out `2000rpm_20Nm`; M2 holds out `20Nm-2000rpm`.
Training uses three overlapping windows per recording, starting at sample 960000
with stride 16384. These 15 windows cover 5.120 unique seconds per class.
Validation uses all complete 32768-sample windows at stride 16384, starting at zero.
The manifest's `evaluation` entries are an alias for these validation recordings.

Prepare the recordings with the common MCC5 converter. Then run each model once
through 300 updates, saving checkpoints at 50, 100, 200 and 300 updates.
The seed is 41 and the shuffle seed is 1041. The common Adam recipe applies.

```bash
dualres-prepare --manifest configs/diagnostics/duration_pilot.json \
  --raw-map configs/raw/mcc5.json --raw-root /data/raw/mcc5 --output /data/prepared
python -m dualres_ossm.duration_pilot run --method dualres \
  --data-root /data/prepared --output outputs/duration_pilot --device cuda:0
python -m dualres_ossm.duration_pilot run --method mambasl \
  --data-root /data/prepared --output outputs/duration_pilot --device cuda:1
python -m dualres_ossm.duration_pilot select --output outputs/duration_pilot
```

Run `select` after both methods finish. It selects one shared duration from the
mean validation macro-F1 across both models and both folds. Ties use lower mean
validation NLL, then fewer updates. The selected duration and all four candidate
scores are written to `duration_selection.json`. The command evaluates only the
held-out source conditions. Completed configurations are reused.

## Training-setting and motion studies

Run each method, fold and budget in a separate process. Supported methods are
`dualres`, `mambasl`, `patchtst`, `itransformer` and `mscresnet`. Both studies use
seed 41 and shuffle seed 1041.
The command rejects completed training or final-result metadata from another seed.
Use a separate output directory for any older diagnostic run.

```bash
dualres-diagnostic --study tuning --method mambasl --fold M1 \
  --budget primary --config-root configs/diagnostics \
  --data-root /data/prepared --output outputs/diagnostics --device cuda:0
dualres-diagnostic --study motion --method mscresnet --fold M2 \
  --budget largest --config-root configs/diagnostics \
  --data-root /data/prepared --output outputs/diagnostics --device cuda:1
```

For each source fold, tuning trains candidates at learning rates 0.0001,
0.0005 and 0.001 and retains checkpoints at 300 and 600 updates. It selects
maximum source-validation recording macro-F1. Ties use smaller NLL, fewer
updates, then a learning rate closer to 0.0005. The selection file is written
before target evaluation. Completed configurations are reused.

At the primary budget, training uses three recordings/class with four windows
each. The other three recordings supply four validation windows each. This
gives 6.144 training plus 6.144 validation seconds/class. At the largest budget,
five recordings/class with twelve windows give 30.720 training seconds/class.
The sixth recording supplies 6.144 validation seconds/class. The selected
configuration is then trained on all six recordings with twelve windows each.

The motion study uses three recordings/class with four or twenty-four windows.
The corresponding durations are 6.144 and 36.864 seconds/class. Both test sets
contain 24 recordings, matched for class, severity, nominal speed and load.
The within-motion set uses unused source recordings. The cross-motion set uses
the opposite circulation mode. Full-record predictions average the specified
windows. `configs/diagnostics/` stores all recording roles and sample starts.

## Dependencies and output

Upstream revisions are pinned in `configs/upstreams.json`. TSCMamba uses the
released scalar `scales=64` CWT argument, Morlet wavelet, 64 x 64 resize and
training-data min/max scaling. Original neural campaigns used scikit-learn
1.7.2 where applicable. Later MiniRocket replications and PHM jobs used 1.6.1.
Use a separate environment for that version.

Training outputs include loss histories, training time, parameter counts,
checkpoint storage and peak allocated CUDA memory. Evaluation records scores,
labels, confusion matrices, macro-F1 and accuracy. Historical desktop latency
scripts and their external dependencies are described in `reference_code/README.md`.
