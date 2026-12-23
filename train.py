"""Train one reference model with data supplied by the user."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from forecasts import climatology, scenarios, trees
from prepare import features, load_images, prepare
from protocol import DATA, SEEDS, apply_offsets, calibrate, pinball

MODELS = ["A", "B", "C", "C-aug", "C-seq", "C-seq-aug", "D", "D-wide",
          "D-seq", "D-seq-wide", "D-seq-aug", "D-seq-aug-wide", "Hourly", "Seasonal"]
STAGES = ["train", "selection", "library", "calibration", "comparison", "test"]


def fit(args, inputs):
    times, power, order, issue, stage, plans, observed, targets = inputs
    parts = {name: np.flatnonzero(stage == name) for name in STAGES}
    if args.smoke:
        for name, rows in parts.items():
            parts[name] = rows[np.linspace(0, len(rows) - 1, 256, dtype=int)]
    train = parts["train"]
    evaluate = np.concatenate([parts[name] for name in STAGES[3:]])
    raw, normalized = features(times, power)
    history = power[issue[:, None] + np.arange(-30, 1)]
    target = targets[args.schedule]
    model = args.model
    epoch = None
    if model == "A":
        prediction = trees(history, raw[issue, 1:], target, train, evaluate, args.seed)
    elif model in ("Seasonal", "Hourly"):
        prediction = climatology(times[issue], target, train, evaluate, model == "Seasonal")
    else:
        import torch
        from networks import fit_network
        device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
        trajectory = model.startswith("D")
        frames = 0 if model == "B" else (6 if "seq" in model else 1)
        frame_index = np.empty((len(issue), frames), dtype=int)
        images = None
        if frames:
            active = np.concatenate(list(parts.values()))
            rows = issue[active, None] + np.arange(1 - frames, 1)
            needed, inverse = np.unique(rows, return_inverse=True)
            frame_index[active] = inverse.reshape(rows.shape)
            images = load_images(args.shards, order, needed)
        output, epoch = fit_network(
            normalized, issue, images, frame_index, observed if trajectory else target,
            parts, args.seed, "aug" in model, 1 if args.smoke else 10, device)
        if trajectory:
            bank = parts["library"]
            if model.endswith("-wide"):
                bank = np.r_[parts["selection"], bank]
            prediction = scenarios(history, output, observed, plans[args.schedule],
                                   train, bank, evaluate)
        else:
            prediction = output[evaluate]

    if not np.isfinite(prediction).all() or (prediction[:, 0] > prediction[:, 1]).any():
        raise ValueError("Invalid forecast")
    calibration = parts["calibration"]
    offsets = calibrate(target[calibration], prediction[:len(calibration)])
    test = parts["test"]
    quantiles = prediction[-len(test):]
    truth = target[test]
    _, reserves = apply_offsets(quantiles, offsets)
    digest = hashlib.sha256(prediction.astype("<f8").tobytes()).hexdigest()
    records = pd.read_csv(DATA / "forecast_hashes.csv")
    match = records[(records.model == model) & (records.schedule == args.schedule)
                    & (records.seed == args.seed)]
    report = dict(model=model, schedule=args.schedule, seed=args.seed, smoke=args.smoke,
                  selected_epoch=epoch, windows=len(test), offsets=offsets.tolist(),
                  loss=pinball(truth, quantiles).mean(0).tolist(),
                  coverage90=float(np.mean(truth <= reserves[:, 4])),
                  reserve90=float(reserves[:, 4].mean()), raw_quantiles_sha256=digest,
                  matches_historical_fit=None if args.smoke or match.empty else
                  digest == match.iloc[0].raw_quantiles_sha256)
    if model in ("A", "B", "C", "C-aug", "D") and not args.smoke:
        from calibration import compare_policies
        policies = compare_policies(target, prediction[:, 1], history, times[issue], parts)
        report["policy_comparison"] = {
            name: {"coverage": float(np.mean(truth <= values)), "reserve": float(values.mean())}
            for name, values in policies.items()
        }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shards", type=Path)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--schedule", choices=["fixed", "smart"], required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=42)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="256 windows per stage, one neural epoch")
    options = parser.parse_args()
    fit(options, prepare(options.shards))
