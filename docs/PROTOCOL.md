# Evaluation contract

Assign source and target roles at the recording or physical-unit level **before
windowing**. Never shuffle pooled windows into source and target sets. The
released manifests store exact sample starts in the prepared 64-kHz recordings.

| Dataset | Classes | Held-out distinction |
|---|---:|---|
| Paderborn | 3 | Bearing identity; combined faults excluded |
| CWRU | 4 | Operating condition |
| KAIST | 5 | Operating condition |
| UORED-VAFCLS | 3 | Bearing identity, grouped across stages |
| HUST | 7 | Bearing geometry |
| Ottawa | 5 | Speed-profile group |
| MCC5-THU | 8 | Circulation mode with differing severity composition |

Bearing support uses three 32768-sample windows at stride16384 from the first
sample of each selected recording: **1.024 unique seconds/class**, not 1.536.
Evaluation prefixes use the original fixed number of windows recorded in the
manifest; one target recording produces one prediction.

MCC5 support starts at second15. Each selected source recording supplies four,
eight or twelve **non-overlapping** windows in the scaling study. The fixed-duration
allocation study uses one recording with twelve windows, three with four each,
or six with two each. Its additional manifests are in `configs/allocations/`.
The primary setting uses three
recordings/class and four windows/record. M1 uses low-severity torque circulation
as source; M2 uses high-severity speed circulation. Opposite-mode targets include
available severities. This is not an isolated test of motion mode or unseen
physical gearboxes. All budgets and folds are specified rather than selected by
their target score.

Use direct supervised training, seed 41 by default and seeds 41-45 for the
five-seed studies listed in `docs/RUNS.md`. Use CE, Adam learning
rate0.0005, exponential decay0.99, microbatch4, sample-weighted gradient
accumulation over the entire support before each optimizer step. Bearings use
100 updates; MCC5 uses300. Classical comparators use their documented fitting
procedures, not this neural optimizer. The benchmark uses the final checkpoint.
The separate training-setting diagnostic selects checkpoints using source-domain
validation. Both diagnostics use seed 41 and shuffle seed 1041. No command
selects checkpoints using target performance.

Neural methods average window softmax probabilities. MiniRocket averages
window decision scores. Spectral–SVM averages softmax-normalized decision
margins. Macro-F1
includes every declared class; absent predicted classes receive zero F1. Average
the two fold scores equally. Seed SD is the sample SD over fold-averaged seed
scores, not over correlated windows.

These datasets were inspected during method development. Fixed terminal
evaluation prevents checkpoint selection on targets, but does not erase prior
development exposure or dataset acquisition confounds. Paderborn reserved
confirmation bearings K001/KA30/KI21/KB23 are excluded from published development
manifests. UORED's manufacturer/stage/condition confounds and HUST's geometry
shift limit causal interpretation. No universal invariance or SOTA is implied.

Training wall time, registered parameters, serialized bytes, allocated GPU
memory and inference latency are different quantities. Never infer deployment
latency from parameters or shared-host training time. Hardware measurements must
state precision, preprocessing, batch size, synchronization and device.

PHM2009: 14 case classes; opposite-repeat folds; three source recordings/class with four non-overlapping windows each, starting at 1 s; 6.144 s/class and 300 terminal updates. Exact IDs/starts are in phm2009.json.
