# Experimental protocol

## Windows and partitions

All six input shards are sorted together by timestamp. A forecast uses 31 observations from t−30 through t. Each retained window spans 46 consecutive one-minute records on a single Pacific calendar date, including the 15 future labels. The records preserve seconds. The verified source snapshot contains valid RGB frames. The reference loader requires matching file hashes before using this property.

| Stage | Local dates with windows | Windows | Use |
| --- | ---: | ---: | --- |
| 2017 train | 154 | 70,830 | Parameter fitting and target scales |
| 2018 selection | 67 | 31,299 | Epoch selection |
| 2018 library | 39 | 13,948 | Complete trajectory errors |
| 2018 calibration | 38 | 14,676 | Additive offsets and event cutoffs |
| 2018 comparison | 48 | 19,498 | Development comparison |
| 2019 test | 171 | 75,546 | Evaluation |

The 192 eligible 2018 dates were split at rounded cumulative fractions of 35%, 55% and 75%. The original comparison used A once with random state 42 and B, C and D with seeds 42, 123 and 2024. The expanded analyses were designed after the initial 2019 results were available. They used the same test windows and the ordered seeds 42, 123, 2024, 7, 19, 73, 314, 512, 1024 and 4096. All fits use separate calibration offsets by schedule. Single fits for A and the empirical baselines use the label 42.

## Reference algorithm

```text
Order observations by UTC time and validate local-date partitions.
Estimate a training-only seasonal power profile at the 95th percentile.
For each issuance and each schedule
    Construct the 15 scheduled powers using information at issuance.
    Sum the positive one-minute power deficits and divide by 60.
For each model and training seed
    Fit on training windows and select neural epochs on selection windows.
    For a trajectory model
        Store observed minus predicted power as whole 15-step residuals.
        Retrieve 128 neighbors by current power and historical variability.
        Add each residual path to the forecast and floor powers at zero.
        Take P50 and P90 of the resulting cumulative shortfalls.
    For a direct model
        Estimate P50 and P90 of the shortfall directly.
    Estimate signed calibration offsets on calibration windows.
    Score raw quantiles and nonnegative reserves on test windows.
For each paired resample
    Rebuild mean policy curves from window-weighted daily sums.
    Interpolate inside the common coverage range.
    Compute paired relative changes and their contrasts.
```

Fixed holds the issuance power constant. Smart Persistence rescales the seasonal profile using the ratio of observed to profile power, clipped to [0, 1.5]. The reference uses fixed UTC−8, half-hour bins, a circular seasonal radius of max(30, nearest available training day distance + 7) days, and linear interpolation between bin centers. The 2017 observations for the profile follow the decimal representation of float32 PV. The current and future power series retain their binary precision. A profile value of at most 0.1 kW at issuance triggers persistence. A future profile value at or below this threshold sets the scheduled value to zero. The training peak caps the schedule.

The numeric encoder uses standardized PV and four cyclic features based on local hour and day of year. The mean and population standard deviation use 107,714 training-year records. Visual inputs contain one or six 64 × 64 RGB frames stacked in chronological channel order. Training augmentation applies with probability 0.5. One gain per channel from [0.85, 1.15] and one shared brightness factor from [0.9, 1.1] apply across a sequence. Gains use a separate generator seeded by the training seed plus 761. Intensities are clipped to [0, 1].

Neural training uses AdamW, learning rate 0.001, weight decay 0.0001, batch size 256, gradient norm limit 1, up to ten epochs and patience three. Each target is divided by its training standard deviation. Direct models minimize mean P50/P90 pinball loss with ordered cumulative softplus outputs. Trajectory models minimize power MSE. The Euclidean neighbor search uses issuance power and the population standard deviation of the 31 historical readings, each scaled by the training-window standard deviation.

## Calibration and inference

The median uses the median P50 residual. The eight policy levels use quantiles of the P90 residual with the higher order statistic. Reserve is floored at zero and the corrected median is clipped to the nominal 90% reserve. The separate rolling and adaptive procedures start with 14,676 calibration residuals. Before issuing at t they consume available test labels through t−900 seconds in UTC. The adaptive update uses the past adaptive miss, step 0.005 and risk bounds [0.01, 0.30].

Mean losses and coverage are averaged over fits. Uncovered energy per miss divides pooled uncovered kWh by pooled misses. Large shortfalls exceed the schedule-specific empirical 90th percentile of calibration outcomes. For dual skill, average both pinball losses before taking the ratio to the corresponding seasonal hourly average. The seasonal baseline groups local hours by DJF, MAM, JJA and SON. Sparse groups fall back to the same hour and then the training population, with minima of 200 windows and five dates.

Each bootstrap uses 5,000 draws and seed 42. The original analysis resamples whole test dates with the three neural fits held fixed. The expanded analysis also resamples ten fit identifiers. Paired comparisons share the same identifiers. For independent draws the comparator B uses the second seed stream. All models and both schedules share the same sampled dates. Three- and seven-day blocks are sampled within uninterrupted date runs, truncated to the original run length. Shorter runs stay intact.

The mean curve uses separately averaged coverage and reserve at each policy. At ties use the smallest reserve. Interpolate on the unrounded common range and compute 100 × (first / comparator − 1). At least 95% of draws must support the target for a pointwise percentile interval. A blank interval indicates inadequate support or an unavailable point estimate. A negative change denotes lower loss or reserve for the first model. Differences between changes use percentage points.

## Files and precision

- `sources.csv` lists the six external files. `splits.csv` gives exact local dates and counts. `window_hashes.csv` hashes each stage's chronologically sorted UTC issuance times as little-endian signed 64-bit Unix seconds.
- `forecast_hashes.csv` hashes the uncalibrated two-column P50/P90 matrix in calibration, comparison and test order as row-major little-endian float64 bytes. These fingerprints support independent comparisons to the study fits. They are distinct from the release file checksums and were calculated when preparing this implementation.
- `offsets.csv` records the median and eight policy offsets in kWh. Numeric field suffixes indicate thousandths, e.g. p875 means 87.5%. The archived offsets document the historical fits. Newly trained models compute their own offsets.
- `scores.csv` contains run totals by schedule and event group. Raw hits use the raw P90 and misses use the calibrated nominal 90% policy. Loss, uncovered energy and reserve sums use kWh. Summing overlapping windows serves metric computation only.
- `daily.csv` contains per-date window counts, P90 loss sums and eight pairs of covered counts and reserve sums for the curve comparisons. Coverage, support and skill in outputs are fractions. Fields ending in pct or pp are percentages or percentage points.
- `SHA256SUMS` covers the public files except the manifest itself. The split and prediction fingerprints permit checks against regenerated arrays. A checksum alone cannot establish when an experiment was frozen.
