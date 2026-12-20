# DualRes

**When Labels Are Scarce: An Oscillatory State Space Model for Vibration Diagnosis**

Mainak Mallick and Seung-Kyum Choi · Georgia Institute of Technology · ICLR 2027

[Project page](https://dualres.github.io/) · [Paper](https://arxiv.org/abs/2609.27411) · [Video](https://dualres.github.io/#video) · [Experiment guide](docs/RUNS.md) · [Citation](#citation)

DualRes classifies machine faults from short vibration recordings. A short spectral
window captures rapid changes. A longer window separates nearby frequencies.
The model aligns the two views in time and uses oscillatory memory to track
patterns across frames. The encoder has **39,528 parameters**.

This repository contains the model, the 12-method comparison, five controlled
variants, and the recording splits for six bearing datasets, MCC5 and the PHM2009
gearbox pilot. See the [architecture](docs/ARCHITECTURE.md) and the
[evaluation protocol](docs/PROTOCOL.md).

## Try the model on a CPU

Use Python 3.10 on Linux or WSL. To run the GPU experiments later, install the
CUDA build of PyTorch in the same environment before you install the package.
See the [tested versions](docs/ENVIRONMENT.md).

```bash
git clone https://github.com/dualres/DualRes.git
cd DualRes
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip 'setuptools>=68' wheel
python -m pip install -e .
```

The example uses a randomly initialized model and one synthetic window of
32,768 samples. This corresponds to 0.512 seconds at 64 kHz. The reference
backend runs on the CPU without the CUDA scan.

```python
import torch
from dualres_ossm import DualResOSSM
from dualres_ossm.data import normalize

model = DualResOSSM(num_classes=8, backend="reference").eval()
window = normalize(torch.randn(1, 32768))
with torch.inference_mode():
    logits = model(window)
print(logits.shape)  # torch.Size([1, 8])
```

Run the CPU tests without the research datasets.

```bash
python -m unittest discover -s tests -v
```

## Run the benchmark

### 1. Install the benchmark dependencies

Use a CUDA-enabled PyTorch installation for neural training. The
[environment guide](docs/ENVIRONMENT.md) lists the tested versions.
The [experiment guide](docs/RUNS.md) specifies the separate scikit-learn
versions for the classical replications.

```bash
python -m pip install mamba-ssm==2.3.1 --no-build-isolation
python -m pip install -r requirements-comparators.txt
```

To run all comparators, fetch the six upstream repositories at the commits
in [the dependency list](configs/upstreams.json). Keep their original licenses.
See [third-party credits](docs/THIRD_PARTY.md) and [method adaptations](docs/ADAPTATIONS.md).

```bash
dualres-fetch --pins configs/upstreams.json --output external
export DUALRES_UPSTREAMS="$PWD/external"
```

### 2. Prepare the recordings

Obtain the raw recordings separately. Follow the [dataset guide](docs/DATA.md)
for the required files and channels. Replace the two data paths below with
your own paths. This example uses three recordings per class and four disjoint
windows per recording, for 6.144 labelled seconds per class.

```bash
dualres-prepare --manifest configs/manifests/mcc5_r3_w4.json \
  --raw-map configs/raw/mcc5.json --raw-root /data/raw/mcc5 \
  --output /data/prepared
```

### 3. Train and evaluate DualRes on MCC5

Each job uses both folds. Use a separate output directory for each combination
of method, manifest and seed. Finish training both folds before evaluation.

```bash
dualres-benchmark train --method dualres \
  --manifest configs/manifests/mcc5_r3_w4.json \
  --data-root /data/prepared --output outputs/dualres_mcc5_41 \
  --seed 41 --device cuda:0

dualres-benchmark evaluate --method dualres \
  --manifest configs/manifests/mcc5_r3_w4.json \
  --data-root /data/prepared --output outputs/dualres_mcc5_41 --device cuda:0
```

### 4. Run the other configurations

Use [the experiment list](configs/experiments.json) to select the method,
manifest and seed. Run one method per process. MiniRocket and Spectral-SVM
use the CPU. The neural methods use CUDA.

| Study | Method identifiers |
|---|---|
| Proposed model | `dualres` |
| Time-series models | `mambasl`, `patchtst`, `itransformer`, `crossformer`, `medformer`, `moderntcn`, `tscmamba` |
| Diagnosis models | `mscresnet`, `tfn_sttf` |
| Classical methods | `minirocket`, `spectral_svm` |
| Shared spectral frontend | `dual_mamba` |
| Component controls | `short_only`, `long_only`, `no_rotation`, `no_jitter` |

For the main comparison, use seeds 41–45 for the neural methods and
MiniRocket. Spectral-SVM uses one deterministic run per fold. Average both
folds within each seed before calculating the mean and sample standard
deviation across seeds.

```bash
dualres-aggregate --input-root outputs --output outputs/summary.json
```

The standalone `dualres-train` and `dualres-evaluate` commands use their own
checkpoint format. Use the same command family for training and evaluation.

## Repository guide

| Path | Contents |
|---|---|
| [Model](src/dualres_ossm/model.py) | Spectral frontend, oscillatory memory, CPU and CUDA implementations |
| [Benchmark](src/dualres_ossm/benchmark.py) | Training and evaluation for the comparison methods |
| [Base manifests](configs/manifests/) | Recording assignments and window positions for both folds |
| [Allocation studies](configs/allocations/) | Alternative distributions of 12 labelled windows across recordings |
| [Diagnostics](configs/diagnostics/) | Training duration, training settings and motion transfer |
| [Verification](docs/VERIFICATION.md) | Test scope and verification records |
| [Research snapshots](reference_code/README.md) | Historical adapters and profiling procedures |

The repository excludes raw data, trained weights and experiment logs.
The training and evaluation commands generate checkpoints and results locally.

## Citation

```bibtex
@inproceedings{mallick2027dualres,
  title     = {When Labels Are Scarce: An Oscillatory State Space Model for Vibration Diagnosis},
  author    = {Mainak Mallick and Seung-Kyum Choi},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://arxiv.org/abs/2609.27411}
}
```
