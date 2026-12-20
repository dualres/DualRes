# DualRes (ICLR 2027)

### Official implementation of [When Labels Are Scarce: An Oscillatory State Space Model for Vibration Diagnosis](https://arxiv.org/abs/2609.27411)

[Mainak Mallick](https://mainakmallick.github.io/) and [Seung-Kyum Choi](https://www.me.gatech.edu/faculty/choi) · Georgia Institute of Technology

🚩 The [project page](https://dualres.github.io/) includes a [video overview](https://dualres.github.io/#video) and an interactive [gearbox comparison](https://dualres.github.io/#results).

🚩 The [ICLR benchmark](docs/RUNS.md) includes 12 methods, six bearing datasets and two gearbox studies. The [first preprint](https://arxiv.org/abs/2609.27411v1) compared nine methods.

## Key Designs

🌟 **Two spectral resolutions.** A 4 ms window captures brief impacts. A 16 ms window separates nearby frequencies. DualRes aligns the centers of both windows to describe the same instant.

🌟 **Selective oscillatory memory.** Each memory state learns an oscillation frequency. The input controls how much of the previous state to retain. As retention decreases, the model gives the new observation more weight.

![DualRes architecture. Two aligned spectral views feed an oscillatory scan, a gated readout, temporal pooling and a classifier.](pic/model.png)

The [encoder](src/dualres_ossm/model.py) maps 0.512 seconds of vibration to 249 frames and has **39,528 parameters**. See the [model description](docs/ARCHITECTURE.md) for the full update rule.

## Results

We split the data by recording or physical unit before extracting windows. The tables report recording-level macro-F1 and accuracy in percent. We averaged the two folds for each seed, then calculated the mean and sample standard deviation across five seeds.

### Bearing diagnosis

With **1.024 labelled seconds per class**, DualRes led the three methods below on four datasets. DualRes and MambaSL tied on Ottawa. MiniRocket led on HUST.

![Table 1. Macro-F1 and accuracy for DualRes, MambaSL and MiniRocket on Paderborn, CWRU, KAIST, UORED, HUST and Ottawa.](pic/table1.png)

<details>
<summary>Compare all 12 methods on the six bearing datasets</summary>

![Figure 9. Recording-level macro-F1 by method and bearing dataset, with error bars for repeated runs.](pic/bearings.png)

Error bars show one sample standard deviation. Spectral-SVM uses one deterministic run per fold.

</details>

### Gearbox diagnosis

On MCC5, DualRes reached **47.75% mean macro-F1** with **6.144 labelled seconds per class**. MSCResNet reached **35.69%**, a difference of **12.06 percentage points**.

![Table 2. MCC5 macro-F1 and accuracy for DualRes, MSCResNet and MiniRocket at five labelled durations.](pic/table2.png)

### How should we allocate a fixed label budget?

At 6.144 seconds per class, each method can use 12 windows. DualRes scored highest when it used **four windows from each of three recordings**. The other two allocations used one recording or six recordings.

![Figure 4. MCC5 macro-F1 as recording coverage and duration increase together, duration increases within six recordings, or allocation changes at fixed duration.](pic/label_budget.png)

## Inference Efficiency

The MCC5 model has **40,048 parameters** including the classifier. On an NVIDIA RTX A4000, median inference time was **1.75 ms per window** with batch size one and FP32.

![Figure 6. MCC5 macro-F1 versus parameter count and inference time per window.](pic/efficiency.png)

This figure averages both folds of the initial run at 6.144 labelled seconds per class. Filled markers indicate GPU measurements. Open markers indicate CPU measurements with four threads.

## Getting Started

### 1. Install DualRes

Use Python 3.10 on Linux or WSL. For GPU training, install CUDA-enabled PyTorch after you activate the environment and before you install DualRes. See the [tested environment](docs/ENVIRONMENT.md).

```bash
git clone https://github.com/dualres/DualRes.git
cd DualRes
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip 'setuptools>=77.0.3' wheel
python -m pip install -e .
```

### 2. Try the model on a CPU

This example uses random weights and one synthetic window of 32,768 samples at 64 kHz. It requires no dataset or CUDA installation.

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

### 3. Install the benchmark dependencies

Neural training uses the CUDA scan. The [experiment guide](docs/RUNS.md) lists the scikit-learn versions for the classical methods.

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

### 4. Prepare the data

Download the datasets from the sources in the [dataset guide](docs/DATA.md). Keep the specified recording names and channels. The example below uses MCC5. Replace the raw and prepared data paths with your own paths.

```bash
dualres-prepare --manifest configs/manifests/mcc5_r3_w4.json \
  --raw-map configs/raw/mcc5.json --raw-root /data/raw/mcc5 \
  --output /data/prepared
```

### 5. Train and evaluate

The following commands train DualRes on both MCC5 folds, then evaluate the saved checkpoints. Use a separate output directory for each method, manifest and seed.

```bash
dualres-benchmark train --method dualres \
  --manifest configs/manifests/mcc5_r3_w4.json \
  --data-root /data/prepared --output outputs/dualres_mcc5_41 \
  --seed 41 --device cuda:0

dualres-benchmark evaluate --method dualres \
  --manifest configs/manifests/mcc5_r3_w4.json \
  --data-root /data/prepared --output outputs/dualres_mcc5_41 --device cuda:0
```

### 6. Reproduce the comparisons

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

<details>
<summary>Repository guide and experiment files</summary>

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

</details>

## Acknowledgements

We thank the authors of [Mamba](https://github.com/state-spaces/mamba), [MambaSL](https://github.com/yoom618/MambaSL), [Medformer](https://github.com/DL4mHealth/Medformer), [ModernTCN](https://github.com/luodhhh/ModernTCN), [MiniRocket](https://github.com/angus924/minirocket), [TSCMamba](https://github.com/Atik-Ahamed/TSCMamba) and [TFN](https://github.com/ChenQian0618/TFN) for making their code available.

The [PatchTST repository](https://github.com/yuqinie98/PatchTST) inspired the layout of this README. See [all method credits](docs/THIRD_PARTY.md) and [dataset sources](docs/DATA.md).

## Contact

For questions about DualRes or the benchmark, please [open a GitHub issue](https://github.com/dualres/DualRes/issues).

## License

The DualRes code is available under the [Apache License 2.0](LICENSE). Third-party code and datasets retain their original licenses.

## Citation

If you use DualRes in your research, please cite our paper.

```bibtex
@inproceedings{mallick2027dualres,
  title     = {When Labels Are Scarce: An Oscillatory State Space Model for Vibration Diagnosis},
  author    = {Mainak Mallick and Seung-Kyum Choi},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://arxiv.org/abs/2609.27411}
}
```
