# Third-party implementation

The federated algorithms use PFLlib, based on [upstream commit 0169ba7e412c](https://github.com/TsingZ0/PFLlib/tree/0169ba7e412c9856a08bb3faefab1e35f538a3c1). Its Apache License 2.0 is included at `vendor/pfllib/LICENSE`.

The project adds the wearable residual network and training/checkpoint wrappers (`tb_models.py`, `tb_main.py`, `tb_main_sbn.py`) and wearable-model branches in `main.py`. The repository refactor updates dataset locations and Python launch paths. Modified upstream files carry a change notice. Source references credited by PFLlib are retained with the distributed code. The algorithm implementations remain under `vendor/pfllib/system/flcore/`.

Dataset licenses are provided by the respective dataset owners. The code archive does not redistribute the datasets.
