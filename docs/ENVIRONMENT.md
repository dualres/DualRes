# Tested environment

The research environment uses Ubuntu 22.04 under WSL2, Python 3.10 and NVIDIA
RTX A4000 GPUs. The following installed versions were recorded during export:

| Dependency | Version |
|---|---|
| PyTorch | 2.5.1+cu118 |
| mamba-ssm | 2.3.1 |
| NumPy | 2.2.6 |
| SciPy | 1.15.3 |
| scikit-learn | 1.7.2 |

Install the CUDA-enabled PyTorch wheel before building mamba-ssm against it.
The package's general dependency ranges are installation requirements, not a
claim that all version combinations have been tested. CPU unit tests use the
explicit reference backend; research training requires the official CUDA scan.
