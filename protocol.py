"""Study definitions shared by the training and aggregate-replay workflows."""
from pathlib import Path
import hashlib

import numpy as np

DATA = Path(__file__).resolve().parent / "data"
SEEDS = [42, 123, 2024, 7, 19, 73, 314, 512, 1024, 4096]
POLICIES = np.array([.75, .8, .85, .875, .9, .925, .95, .975])


def fingerprint(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def shortfall(schedule, actual):
    """One-minute kW readings to cumulative positive deficit in kWh."""
    return np.maximum(schedule - actual, 0).sum(axis=-1, dtype=np.float64) / 60


def pinball(observed, forecasts):
    residual = observed[:, None] - forecasts
    return np.maximum(residual * [.5, .9], -residual * [.5, .1])


def calibrate(observed, forecasts):
    """Fit only on the 2018 calibration partition, separately for each fit."""
    errors = observed[:, None] - forecasts
    median = np.quantile(errors[:, 0], .5, method="higher")
    policy = np.quantile(errors[:, 1], POLICIES, method="higher")
    return np.r_[median, policy]


def apply_offsets(forecasts, offsets):
    reserves = np.maximum(0, forecasts[:, 1, None] + offsets[1:])
    median = np.clip(forecasts[:, 0] + offsets[0], 0, reserves[:, 4])
    return median, reserves


def schedules(power, profile, issue, cap):
    future = issue[:, None] + np.arange(1, 16)
    fixed = np.broadcast_to(power[issue, None], future.shape)
    index = np.clip(power[issue] / np.maximum(profile[issue], .1), 0, 1.5)
    smart = index[:, None] * profile[future]
    smart = np.where(profile[issue, None] <= .1, fixed, smart)
    smart[profile[future] <= .1] = 0
    return {"fixed": fixed, "smart": np.clip(smart, 0, cap)}


def matched(coverage, reserve, target):
    """Vectorized interpolation on monotone curves. Retain the first point at ties."""
    if (np.diff(coverage, axis=1) < -1e-12).any():
        raise ValueError("Coverage must be nondecreasing")
    inside = (coverage[:, 0] <= target) & (target <= coverage[:, -1])
    result = np.full(len(coverage), np.nan)
    rows = np.flatnonzero(inside)
    right = (coverage[rows] < target).sum(axis=1)
    previous = coverage[rows, np.maximum(0, right - 1)]
    left = (coverage[rows] < previous[:, None]).sum(axis=1)
    lower = coverage[rows, left]
    width = coverage[rows, right] - lower
    fraction = np.divide(target - lower, width, out=np.zeros_like(lower, dtype=float), where=width > 0)
    result[rows] = reserve[rows, left] + fraction * (reserve[rows, right] - reserve[rows, left])
    return result
