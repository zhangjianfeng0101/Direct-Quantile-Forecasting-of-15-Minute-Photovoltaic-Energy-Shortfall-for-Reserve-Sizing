# Photovoltaic energy shortfall and reserve sizing

Independent reference implementation for **Direct Quantile Forecasting of 15-Minute Photovoltaic Energy Shortfall for Reserve Sizing** by Jianfeng Zhang, Liqun Liu and Yaowang Pei.

This repository provides two ways to check the main results. The CPU workflow uses daily and run-level statistics from the study. The training workflow starts from the public SKIPP'D observations and fits a selected model from scratch. The original laboratory software and fitted weights are private.

## Reproduce the main tables on a CPU

Use Python 3.12 in a fresh environment. From the directory containing this README, run

```sh
python -m pip install -r requirements.txt
python -B replay.py
python -B -m unittest -v test_reference
```

The analysis runs offline once the dependencies are installed. It checks SHA-256 digests before analysis. The tests check published values, the 15-minute outcome delay, limits of interpolation and zero clipping. Use `python -B replay.py --output separate-results` to choose another output directory.

| Generated file | Contents | Paper locations |
| --- | --- | --- |
| results/scores.csv | Raw loss, seasonal hourly skill, coverage, reserve and pooled uncovered energy per miss | Tables 2a, 2c, 7, 8a, S3, S18, selected rows |
| results/curves.csv | Eight nominal policies with pointwise intervals on both coordinates | Figure 4, Tables 3a and S9 |
| results/matched.csv | Mean reserves at 90% and 95% realized coverage and paired relative changes | Tables 3b, 3c, S17 and S23 |
| results/loss_changes.csv | Relative P90 loss differences for selected model pairs | Figure 3c, Tables S15 and S19 |
| results/contrasts.csv | Paired differences between the relative reserve changes in percentage points | Table S23 |

In the Smart Persistence comparison at 95% realized coverage, the numeric network B requires 0.18235 kWh on the interpolated test curve and C-seq-aug requires 0.15562 kWh. The relative change is −14.66% with a pointwise 95% interval of −19.64% to −4.08% for paired seeds and whole days. Under Fixed at 90%, joint support is 90.56%. The interval is left blank.

## Train from the public data

The study used the [SolarBench processed SKIPP'D ground observations](https://huggingface.co/datasets/solarbench/SKIPPD/tree/0bace3791604e6dbdd46e9f8e3f110e0d41b5aed/ground). Download the six Parquet shards in that directory into a single local directory called `ground`. The exact names, byte sizes and SHA-256 digests are in `data/sources.csv`. All six shards form one chronological series. Their storage names do not define the experimental split.

The following examples use the environment versions tested for the reference implementation. For GPU training, install a compatible CUDA build of PyTorch 2.2.2 before installing the training requirements. The input check reads six source files. A full visual run decodes the required frames into memory, so allow several GB of free RAM. The CPU option uses float32.

```sh
python -m pip install -r requirements-training.txt
python -B prepare.py ground
python -B train.py ground --model C-seq-aug --schedule smart --seed 42 --smoke
python -B train.py ground --model A --schedule fixed
python -B train.py ground --model B --schedule smart --seed 42
python -B train.py ground --model C-seq-aug --schedule smart --seed 42
python -B train.py ground --model D-seq-aug-wide --schedule smart --seed 42
```

Use `--help` to list the model names. Each invocation prints a JSON summary after any training progress messages. The smoke option samples 256 windows per stage and runs one neural epoch. Use full runs for scientific comparisons. A run reports the SHA-256 digest of its raw quantile predictions and compares it with the study fingerprint where available. Floating-point libraries, accelerators and kernel choices can change neural training outcomes. See [validation notes](VALIDATION.md).

| Label | Forecast |
| --- | --- |
| A | Separate gradient-boosted quantile regressors |
| B | Numeric direct quantiles |
| C, C-aug, C-seq, C-seq-aug | Direct quantiles with sky imagery |
| D, D-wide, D-seq, D-seq-wide, D-seq-aug, D-seq-aug-wide | Power trajectories with 128 conditional residual scenarios |
| Seasonal, Hourly | Conditional empirical shortfall quantiles |

The suffixes seq, aug and wide identify six chronological RGB frames, training-only color gains and the 106-day residual library. The primary library spans 39 days. The wider library includes the 2018 selection dates. The trajectory network predicts power independently of the schedule. The same training seed can be used for either schedule.

The scope covers the main model families, fixed and delayed calibration, selected event scores and paired reserve comparisons. The exploratory RGB remapping, additional distributional baselines, alternate clear-sky fits and all figure-generation routines fall outside this implementation. [Protocol and file definitions](PROTOCOL.md) give the algorithms and evidence boundaries.

## Source and attribution

Y. Nie, X. Li, A. Scott, Y. Sun, V. Venugopal and A. Brandt (2023). [SKIPP’D: A SKy Images and Photovoltaic Power Generation Dataset for short-term solar forecasting](https://doi.org/10.1016/j.solener.2023.03.043). Solar Energy 255, 171–179.

The [SolarBench dataset card](https://huggingface.co/datasets/solarbench/SKIPPD) identifies [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) for the processed dataset. The study authors constructed the temporal partitions, reference schedules, model forecasts, offsets and aggregate statistics. Obtain the original images and observations from the source. The dataset attribution applies to the source data.
