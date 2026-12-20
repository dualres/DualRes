# Release verification

## Original nine-method package

The original release passed parameter-count, frame-alignment, normalization,
gradient, checkpoint-loading and recording-separation checks. Export comparisons
with the research implementation are recorded in `verification.json`.
Fourteen base manifests, five command-line entry points and seven CPU unit tests
passed. Conversion was compared with the original cache on one source recording
from each of eight datasets. See `preparation_checks.json` and `adapter_checks.json`.

The original archive also passed a software test on one CWRU fold for all nine
methods. Each neural method completed two optimizer updates. MiniRocket
completed one training run. Checkpoint loading and one-record evaluation passed
in fresh processes. `smoke_checks.json` identifies the tested archive and scope.

## Revision package

The revision adds MSCResNet, TFN-STTF, Spectral-SVM, same-STFT Mamba and four
component controls. Seven neural additions were compared with the research
implementations on synthetic inputs. Training-mode and evaluation-mode outputs,
finite gradients and checkpoint loading passed. Maximum output difference was
4.77e-7. CPU/CUDA construction of frequency and Hann-window tensors gives small
initialization differences, recorded in `revision_checks.json`.

The eight bispectral features matched the research implementation exactly.
Checks also cover raw-input access for Spectral-SVM, neural normalization,
19 manifests, command help, fold/seed aggregation and paired differences.
`revision_checks.json` records source hashes and check results. These checks
used zero optimizer updates and zero benchmark runs.

## Complete campaign verification

The complete experimental campaign has been rerun through the packaged entry
points.

The benchmark, controls and diagnostic commands use the portable package.
Historical profiling excerpts retain the dependencies listed in
`reference_code/README.md`. `CHECKSUMS.json` records delivered file hashes.

## Paper-protocol alignment

The diagnostic executable and its metadata use seed 41. Reuse checks reject
completed diagnostics from another seed. The experiment list includes the
five-seed MCC5 scaling, 12.288-second expanded comparison, PHM2009 pilot and
fixed-duration allocation studies specified in the revised paper.

Two allocation manifests preserve the established MCC5 recording order and
evaluation folds. Their twelve windows per class cover 6.144 labelled seconds.
That alignment release contained fourteen base, two allocation and five diagnostic
manifests. All eleven CPU unit tests passed, including four protocol checks.
No training or target evaluation was run for this packaging update.
`docs/package_alignment_checks.json` records the check scope.

## Appendix G.2 duration-pilot configuration

The package now includes the original source-only duration pilot and its shared
checkpoint-selection command. Recording order, window starts, validation windows,
training recipe and selection rule follow the original implementation.
The package contains fourteen base, two allocation and six diagnostic manifests.
`docs/duration_pilot_checks.json` records configuration, command and unit checks.
This packaging change used zero optimizer updates and zero target evaluations.

## Recording preparation for diagnostic studies

Preparation includes support, evaluation, validation, within-motion and cross-motion
recordings. It checks the longest required sample span across all folds and roles,
including when it reuses a verified output file.

All 22 manifests passed recording-coverage and window-length checks. Each motion
manifest includes 36 recordings that preparation previously omitted. All 21 CPU
unit tests passed. The new entry-point tests use synthetic MAT files.
`docs/motion_preparation_checks.json` records the checks. This update used zero
optimizer updates and zero target evaluations.

## Figure 7 seed coverage

The MCC5 job list specifies seeds 41-45 for all ten neural methods and MiniRocket
at each of the seven label budgets. Spectral-SVM uses one deterministic run per
fold. Scores first average both folds within each seed, then average across seeds.
All 22 CPU unit tests passed. The configuration check covers all 84 method-budget
combinations. `docs/figure7_seed_checks.json` records these checks.
