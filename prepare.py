"""Read the six verified processed SKIPP'D shards. No network access."""
import argparse
import hashlib
import io
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as parquet
from PIL import Image

from protocol import DATA, fingerprint, schedules, shortfall


def load_source(directory):
    frames = []
    for source in pd.read_csv(DATA / "sources.csv").itertuples():
        path = directory / source.name
        if fingerprint(path) != source.sha256:
            raise ValueError(f"Unexpected source bytes for {source.name}")
        frames.append(parquet.read_table(path, columns=["time", "pv"]).to_pandas())
    table = pd.concat(frames, ignore_index=True).sort_values("time")
    times = pd.DatetimeIndex(table.time).tz_convert("America/Los_Angeles")
    power = table.pv.to_numpy(dtype=np.float64)
    if times.hasnans or not times.is_unique or not np.isfinite(power).all() or (power < 0).any():
        raise ValueError("Invalid source observations")
    return times, power, table.index.to_numpy()


def load_images(directory, source_order, needed):
    """Keep only frames used by the selected run in chronological order."""
    original_ids = source_order[needed]
    destination = np.full(len(source_order), -1, dtype=int)
    destination[original_ids] = np.arange(len(needed))
    frames = np.empty((len(needed), 64, 64, 3), dtype=np.uint8)
    start = 0
    for name in pd.read_csv(DATA / "sources.csv").name:
        for batch in parquet.ParquetFile(directory / name).iter_batches(1024, columns=["image"]):
            positions = destination[start:start + len(batch)]
            for j in np.flatnonzero(positions >= 0):
                payload = batch.column(0)[int(j)].as_py()["bytes"]
                with Image.open(io.BytesIO(payload)) as image:
                    if image.mode != "RGB" or image.size != (64, 64):
                        raise ValueError("Expected RGB 64 x 64")
                    frames[positions[j]] = np.asarray(image)
            start += len(batch)
    if start != len(source_order):
        raise ValueError("Incomplete image stream")
    return frames


def split_windows(times):
    """The verified shards have valid images. Reject any gap in the 46 records."""
    seconds = times.as_unit("ns").asi8 // 10**9
    breaks = np.r_[0, np.cumsum(np.diff(seconds) != 60)]
    dates = times.strftime("%Y-%m-%d").to_numpy()
    valid = (breaks[45:] == breaks[:-45]) & (dates[45:] == dates[:-45])
    issue = np.flatnonzero(valid) + 30
    splits = pd.read_csv(DATA / "splits.csv").set_index("date")
    counts = pd.Series(dates[issue]).value_counts().sort_index()
    if not counts.equals(splits.windows):
        raise ValueError("Unexpected date membership or window counts")
    stage = splits.loc[dates[issue], "stage"].to_numpy()
    for record in pd.read_csv(DATA / "window_hashes.csv").itertuples():
        issued = seconds[issue[stage == record.stage]].astype("<i8")
        if hashlib.sha256(issued.tobytes()).hexdigest() != record.utc_seconds_sha256:
            raise ValueError(f"Window mismatch in {record.stage}")
    return issue, stage


def clear_sky(times, power):
    """Quantile climatology in fixed Pacific standard time."""
    standard = times.tz_convert("Etc/GMT+8")
    calendar = standard.dayofyear.to_numpy() - 1
    minute = np.asarray(standard.hour * 60 + standard.minute + standard.second / 60)
    training = times.year == 2017
    centers = np.arange(15, 1440, 30)
    result = np.zeros(len(times))
    for day in np.unique(calendar):
        gap = np.abs(calendar - day)
        distance = np.minimum(gap, 365 - gap)
        subset = training & (distance <= max(30, distance[training].min() + 7))
        values = pd.Series(power[subset]).groupby(minute[subset] // 30).quantile(.95)
        curve = np.interp(centers, 30 * values.index + 15, values, left=0, right=0)
        current = calendar == day
        result[current] = np.interp(minute[current], centers, curve, left=0, right=0)
    return result


def features(times, power):
    local_hour = np.asarray(times.hour + times.minute / 60 + times.second / 3600)
    year_day = np.asarray(times.dayofyear - 1)
    daily = 2 * np.pi * local_hour / 24
    annual = 2 * np.pi * year_day / 365
    raw = np.column_stack((power, np.sin(daily), np.cos(daily),
                           np.sin(annual), np.cos(annual))).astype("float32")
    train = raw[times.year == 2017].astype(float)
    normalized = (raw - train.mean(0)) / train.std(0)
    return raw, normalized.astype("float32")


def prepare(directory):
    times, power, order = load_source(directory)
    issue, stage = split_windows(times)
    # The training climatology used the decimal CSV representation of float32 PV.
    # Observations and the current power retain the original binary precision.
    decimals = power.astype("float32").astype(str).astype(float)
    profile = clear_sky(times, decimals)
    plans = schedules(power, profile, issue, decimals[times.year == 2017].max())
    observed = power[issue[:, None] + np.arange(1, 16)]
    targets = {name: shortfall(plan, observed) for name, plan in plans.items()}
    return times, power, order, issue, stage, plans, observed, targets


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shards", type=Path)
    inputs = prepare(parser.parse_args().shards)
    print("All source and split hashes passed.")
    for name, target in inputs[-1].items():
        test = target[inputs[4] == "test"]
        print(name, len(test), "test windows, zero fraction", np.mean(test == 0))
