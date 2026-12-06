# Causal Modeling and Counterfactual Standardization of Personalization Benefits in Wearable IoT

Code for measuring how a wrist change or a change in activity mix affects the accuracy advantage of a personal activity classifier over a global classifier. The study uses CAPTURE-24, PAAWS FreeLiving R1 and ExtraSensory.

![Wearable evaluation system and causal structure](paper/editable_figures/figure1-system.svg)

## Install

Use Windows and Python 3.13. From the repository root, install the CPU dependencies for the tests and reference figures:

```shell
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

For model training on a CUDA GPU, use `https://download.pytorch.org/whl/cu124` in the first command. The [environment](docs/environment.md) lists the tested hardware and software.

## Render the reference results

```shell
python -m unittest discover -s tests
python run.py tables
python run.py figures
```

These commands use the [included summaries](assets/published/). Generated files go to `results/tables/` and `results/figures/`. The manuscript's [table fragments](paper/tables/) and [figures](paper/figures/) are also included.

## Run the study with raw data

Obtain the recordings from the [dataset providers](docs/data.md) and arrange them as documented. Inspect the plan before starting training:

```shell
python run.py reproduce --plan
python run.py reproduce
```

The [reproduction guide](docs/reproduction.md) gives the command order, inputs, outputs and scope of testing. See the [experiment stages](docs/experiments.md) for individual commands and the [analysis index](docs/revision.md) for the experiments behind specific tables.

## License

Project software is licensed under [Apache 2.0](LICENSE). See [third-party notices](THIRD_PARTY.md) for PFLlib. Figures, tables and numerical summaries are research artifacts. The original recordings are available under each provider's terms.
