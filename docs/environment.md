# Measured environment

The study software was tested on the following Windows system.

| Component | Observed value |
| --- | --- |
| Operating system | Windows 10, build 19045 |
| Python | 3.13.13 |
| GPU | NVIDIA GeForce RTX 4070 SUPER, 12,282 MiB reported memory |
| System RAM | 32 GB installed |
| Logical processors | 32 |
| PyTorch / torchvision in the author environment | 2.6.0+cu124 / 0.21.0+cu124 |
| PyTorch CUDA runtime | 12.4 |
| NVIDIA driver at verification | 621.40 |

The study's Python dependencies are pinned in `requirements.txt`. CUDA and CPU PyTorch installation commands appear in the [README](../README.md#setup) and follow the [official version-specific instructions](https://pytorch.org/get-started/previous-versions/#v260).

The CPU installation was tested in an isolated Windows environment. Total disk use and elapsed time for a full run from raw data have not been measured.
