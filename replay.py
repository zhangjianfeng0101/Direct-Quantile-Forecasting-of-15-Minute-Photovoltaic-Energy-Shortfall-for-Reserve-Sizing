"""Recover paper estimates with the released sufficient statistics."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from protocol import DATA, SEEDS, POLICIES, fingerprint, matched

DRAWS = 5000
TARGETS = [.9, .95]
PRIMARY = "C-seq-aug"


def verify():
    manifest = DATA.parent / "SHA256SUMS"
    for line in manifest.read_text(encoding="utf8").splitlines():
        digest, name = line.split("  ", 1)
        if fingerprint(DATA.parent / name) != digest:
            raise ValueError(f"Checksum mismatch for {name}")
    print("Release checksums passed.")


def day_weights(dates, length):
    rng = np.random.default_rng(42)
    counts = np.ones((DRAWS + 1, len(dates)))
    breaks = np.flatnonzero(np.diff(dates) != np.timedelta64(1, "D")) + 1
    for run in np.split(np.arange(len(dates)), [] if length == 1 else breaks):
        size = len(run)
        if size < length:
            continue
        blocks = (size + length - 1) // length
        starts = rng.integers(size - length + 1, size=(DRAWS, blocks))
        sample = (starts[:, :, None] + np.arange(length)).reshape(DRAWS, -1)[:, :size]
        counts[1:, run] = [np.bincount(row, minlength=size) for row in sample]
    return counts


def seed_weights(generator):
    weights = generator.multinomial(10, np.full(10, .1), size=DRAWS)
    return np.vstack([np.ones(10), weights]) / 10


def interval(series):
    point = series[0]
    sampled = series[1:][np.isfinite(series[1:])]
    support = len(sampled) / DRAWS
    bounds = [np.nan, np.nan]
    if np.isfinite(point) and support >= .95:
        bounds = np.percentile(sampled, [2.5, 97.5])
    return [point, *bounds, support]


def read_daily():
    frame = pd.read_csv(DATA / "daily.csv", float_precision="round_trip")
    calendar = pd.read_csv(DATA / "splits.csv").query("stage == 'test'")
    dates = calendar.date.to_numpy(dtype="datetime64[D]")
    windows = calendar.windows.to_numpy()
    matrix = {}
    for (schedule, model, seed), group in frame.groupby(["schedule", "model", "seed"]):
        np.testing.assert_array_equal(group.date.to_numpy(dtype="datetime64[D]"), dates)
        np.testing.assert_array_equal(group.n, windows)
        matrix[schedule, model, seed] = group.loc[:, "loss90_sum":].to_numpy()
    return dates, windows, matrix


def summarize():
    runs = pd.read_csv(DATA / "scores.csv", float_precision="round_trip")
    runs["loss50"] = runs.loss50_sum / runs.n
    runs["loss90"] = runs.loss90_sum / runs.n
    runs["raw_coverage"] = runs.raw_hits / runs.n
    runs["coverage"] = 1 - runs.misses / runs.n
    runs["mean_reserve"] = runs.reserve_sum / runs.n
    rows = []
    for (schedule, model, group), sample in runs.groupby(["schedule", "model", "group"]):
        for design in ["original", "expanded"]:
            if design == "original" and model not in ("A", "B", "C", "D"):
                continue
            chosen = sample[sample.seed.isin(SEEDS[:3])] if design == "original" else sample
            baseline = runs[(runs.schedule == schedule) & (runs.model == "Seasonal")
                            & (runs.group == group)].iloc[0]
            loss50, loss90 = chosen.loss50.mean(), chosen.loss90.mean()
            misses = chosen.misses.sum()
            rows.append(dict(schedule=schedule, model=model, group=group, design=design,
                             fits=len(chosen), windows=int(chosen.n.iloc[0]),
                             loss50=loss50, loss90=loss90, loss90_sd=chosen.loss90.std(),
                             raw_coverage=chosen.raw_coverage.mean(), coverage=chosen.coverage.mean(),
                             coverage_sd=chosen.coverage.std(), reserve=chosen.mean_reserve.mean(),
                             per_miss=chosen.uncovered_sum.sum() / misses if misses else np.nan,
                             skill90=1 - loss90 / baseline.loss90,
                             dual_skill=1 - (loss50 + loss90) / (baseline.loss50 + baseline.loss90)))
    return pd.DataFrame(rows)


def evaluate(destination):
    dates, windows, matrix = read_daily()
    rng = np.random.default_rng(42)
    paired, second = seed_weights(rng), seed_weights(rng)
    points, comparisons, contrasts, accuracy = [], [], [], []
    for length in (1, 3, 7):
        weights = day_weights(dates, length)
        denominator = (weights @ windows)[:, None]
        for sampling in ("paired", "independent", "original"):
            if sampling == "original" and length != 1:
                continue
            reference_run = length == 1 and sampling == "paired"
            models = [PRIMARY, "B"]
            if reference_run:
                models += ["C-aug", "D-seq-aug", "D-seq-aug-wide", "C", "D"]
            if sampling == "original":
                models = ["A", "B", "C", "D"]
            changes = {}
            for schedule in ("fixed", "smart"):
                estimates, losses = {}, {}
                for model in models:
                    if sampling == "original":
                        fits = [42] if model == "A" else SEEDS[:3]
                        daily = np.mean([matrix[schedule, model, s] for s in fits], axis=0)
                        scores = (weights @ daily) / denominator
                    else:
                        mixture = second if sampling == "independent" and model == "B" else paired
                        scores = sum((weights @ matrix[schedule, model, seed]) * mixture[:, j:j+1]
                                     for j, seed in enumerate(SEEDS)) / denominator
                    losses[model] = scores[:, 0]
                    x, y = np.split(scores[:, 1:], 2, axis=1)
                    if reference_run or sampling == "original":
                        for j, policy in enumerate(POLICIES):
                            points.append([sampling, schedule, model, policy,
                                           *interval(x[:, j])[:3], *interval(y[:, j])[:3]])
                    for target in TARGETS:
                        estimates[model, target] = matched(x, y, target)
                pairs = [(PRIMARY, "B")]
                if reference_run:
                    pairs += [(PRIMARY, other) for other in ["C-aug", "D-seq-aug", "D-seq-aug-wide"]]
                    pairs.append(("C", "D"))
                if sampling == "original":
                    pairs = [("C", "D")]
                for first, other in pairs:
                    key = [schedule, first, other, length, sampling]
                    accuracy.append(key + interval(100 * (losses[first] / losses[other] - 1)))
                    for target in TARGETS:
                        a, b = estimates[first, target], estimates[other, target]
                        delta = 100 * (a / b - 1)
                        comparisons.append(key + [target, a[0], b[0], *interval(delta)])
                        if other == "B":
                            changes[schedule, target] = delta
            if changes:
                for label, control in [("Smart95_less_Smart90", ("smart", .90)),
                                       ("Smart95_less_Fixed95", ("fixed", .95))]:
                    difference = changes["smart", .95] - changes[control]
                    contrasts.append([label, length, sampling, *interval(difference)])

    def save(name, records, columns):
        frame = pd.DataFrame(records, columns=columns.split())
        frame.to_csv(destination / name, index=False)
        return frame

    keys = "schedule first comparator days sampling "
    bounds = "change_pct lo_pct hi_pct support"
    save("curves.csv", points, "sampling schedule model nominal coverage coverage_lo coverage_hi "
         "reserve reserve_lo reserve_hi")
    save("loss_changes.csv", accuracy, keys + bounds)
    save("contrasts.csv", contrasts, "contrast days sampling change_pp lo_pp hi_pp support")
    result = save("matched.csv", comparisons, keys + "target first_kwh comparator_kwh " + bounds)
    headline = result.query("comparator == 'B' and sampling == 'paired' and days == 1")
    print(headline.to_string(index=False, float_format=lambda v: f"{v:.5f}"))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    verify()
    args.output.mkdir(parents=True, exist_ok=True)
    summarize().to_csv(args.output / "scores.csv", index=False)
    evaluate(args.output)
