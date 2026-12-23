"""Alternative P90 policies for A, B, C, C-aug and D (Table S6)."""
from bisect import bisect_left, insort_right
from math import ceil

import numpy as np


def delayed(initial, forecast, truth, seconds):
    """Issue reserves in UTC order. At time t only outcomes through t-900 are known."""
    seconds = np.asarray(seconds, dtype=np.int64)
    count = len(initial)
    if count < 100 or np.any(np.diff(seconds) <= 0):
        raise ValueError("Need a sufficiently large initial buffer and increasing issue times")
    if len(forecast) != len(truth) or len(seconds) != len(truth):
        raise ValueError("Inconsistent test lengths")
    history = np.array(initial, dtype=float, copy=True)
    ranked = sorted(history)
    rolling = np.empty(len(seconds))
    adaptive = np.empty_like(rolling)
    risk = .1
    released = 0
    for i, now in enumerate(seconds):
        while released < i and seconds[released] <= now - 900:
            slot = released % count
            del ranked[bisect_left(ranked, history[slot])]
            history[slot] = truth[released] - forecast[released]
            insort_right(ranked, history[slot])
            missed = float(adaptive[released] < truth[released])
            risk = max(.01, min(.30, risk + .005 * (.10 - missed)))
            released += 1
        for alpha, series in ((.1, rolling), (risk, adaptive)):
            rank = ceil((1 - alpha) * (count + 1))
            series[i] = max(0, forecast[i] + ranked[rank - 1])
    return rolling, adaptive


def compare_policies(truth, raw, history, clock, parts):
    """raw contains calibration, comparison and test predictions in that order."""
    train, cal, test = (parts[key] for key in ("train", "calibration", "test"))
    errors = truth[cal] - raw[:len(cal)]
    forecast = raw[-len(test):]
    offset = np.quantile(errors, .9, method="higher")
    fixed = np.maximum(0, forecast + offset)
    spread = history.std(axis=1)
    edges = np.quantile(spread[train], [1 / 3, 2 / 3])
    classes = np.searchsorted(edges, spread, side="right")
    stratified = fixed.copy()
    for group in range(3):
        pool = classes[cal] == group
        if pool.sum() >= 500 and clock[cal[pool]].normalize().nunique() >= 10:
            selected = classes[test] == group
            local = np.quantile(errors[pool], .9, method="higher")
            stratified[selected] = np.maximum(0, forecast[selected] + local)
    seconds = clock[test].as_unit("ns").asi8 // 10**9
    rolling, adaptive = delayed(errors, forecast, truth[test], seconds)
    return dict(raw=forecast, fixed=fixed, stratified=stratified,
                rolling=rolling, adaptive=adaptive)
