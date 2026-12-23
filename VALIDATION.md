# Validation record

The reference implementation was checked against the study's archived predictions and published estimates. These checks used Python 3.12.12, NumPy 1.26.4, pandas 2.3.3, SciPy 1.16.3, scikit-learn 1.8.0, PyTorch 2.2.2, PyArrow 25.0.1 and Pillow 12.1.1. Neural checks used CUDA with bfloat16 autocasting.

## Input and method checks

- The six input hashes match the pinned SolarBench ground snapshot. All six stage fingerprints matched across 225,797 windows.
- Both shortfall targets agreed window by window. Model A and both empirical baselines reproduced the raw quantiles for both schedules. The 39-day and 106-day sequence scenario calculations were also checked using archived trajectory forecasts.
- The 226 run and schedule records each supply nine recomputed calibration offsets. The 180 original offsets agreed with the frozen comparison. For seed 42, all five P90 policies in the calibration comparison matched on 75,546 test windows for A, B, C, C-aug and D under both schedules.
- The daily replay matched the 24 reserve comparisons and 12 contrasts underlying Table S23. The pooled per-miss estimates and dual skill scores were checked for B, C-seq-aug and D-seq-aug-wide under both schedules.

## Fresh neural training checks

Three complete Smart Persistence runs with seed 42 reproduced the historical raw forecast hashes exactly. These values refer to individual fits. Published ten-seed means use all ten runs.

| Model | Selected epoch | Raw P90 pinball loss in kWh | Nominal 90% coverage |
| --- | ---: | ---: | ---: |
| B | 4 | 0.02055477 | 89.4938% |
| C-seq-aug | 4 | 0.01611019 | 87.0159% |
| D-seq-aug-wide | 2 | 0.02718681 | 78.7375% |

The full multi-seed results in the replay workflow come from the original and expanded study statistics. The fresh training checks cover the three specific neural fits above. For other environments, compare the metrics and the fitted offsets alongside the exact hashes.
