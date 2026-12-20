# Research reference snapshots

These sources expose the adapters and measurement procedures behind the paper.
They are not installed by `pip install -e .`; the supported portable entry
points (including the twelve-method runner) are under `src/dualres_ossm/`.

- `author_protocol_comparison/models.py`: released MambaSL, PatchTST,
  iTransformer, Crossformer, Medformer and ModernTCN configurations and calls.
- `remaining_author_comparators/tscmamba_adapter.py`: source-fitted CWT scaling
  and released TSCMamba configuration; `mcc5_all13_scaling/tscmamba_compat.py`
  records the dependency compatibility wrapper.
- `mcc5_all13_scaling/run_minirocket.py`: MiniRocket transform fitting,
  source-fitted scaling and ridge classification.
- `mcc5_all13_scaling/`: the fixed-budget research training/scoring loop.
- `mcc5_extended_exposure/`: eight/twelve-window extensions.
- `bearing_top3_seeds/`, `mcc5_top3_seeds/`: replication runners.
- `dualres_final_ablations/`: matched component controls.
- `dualres_desktop_costs/`: saved-checkpoint latency and memory procedures.
- `nonbearing_campaign/data.py`, `phm2009_pilot/`: original gearbox readers,
  source roles and the PHM recipe pilot.

These snapshots contain the original nine-method campaign. The standalone
final model is in `src/dualres_ossm/model.py`; experimental model ancestors and
their standalone runners are omitted. These reference excerpts depend on original research helper modules and
experiment-plan files that are not bundled. Changing data or checkpoint paths
alone is insufficient to run them; they are provided for inspection, not as
standalone ablation or profiling commands. No queue launchers are supplied.

The desktop profiler's `DUALRES_NATIVE_INPUT_ROOT` environment variable must
point to the original prepared native-input directory containing `INPUTS.json`
and `inputs/<dataset>.npy`. This replaces a historical fixed directory path;
it does not change timing workloads, preprocessing or aggregation.

Upstream model implementations and dependency installations are not vendored.
Use the authors' repositories and retain their licenses/attribution. MambaSL's
released classification paths supply PatchTST, iTransformer and Crossformer.
The recorded MambaSL revision is ba41e4b0be1bd3909b71b3fc4fae02edf087f5f9;
TSCMamba is 816ab099c2e4fd0fad5b8b206963c8f80dd7a457 with the adapter shown here.
The revisions of all six upstream repositories are recorded in `configs/upstreams.json`.

Original paths containing user names were replaced with `/review_workspace`
or a generic reviewer home. Imports, cache/plan checks and hardware-specific
profiling requirements still need environment adaptation. This is inspection
source, not a claim that those scripts run unchanged in this archive.

For runnable comparisons use dualres-benchmark; these older excerpts remain inspection-only.


The revision provides standalone component controls in
`src/dualres_ossm/controls.py`. Run them through `dualres-benchmark`.
Standalone training-setting and motion studies use `dualres-diagnostic`.
The older excerpts in this directory retain their historical inspection scope.
