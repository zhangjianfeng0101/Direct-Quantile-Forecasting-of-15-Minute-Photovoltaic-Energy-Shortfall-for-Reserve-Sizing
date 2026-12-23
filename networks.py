"""Reference implementations of the numeric, image and trajectory networks."""
from copy import deepcopy

import numpy as np
import torch
from torch import nn


class ForecastNet(nn.Module):
    def __init__(self, frames, trajectory):
        super().__init__()
        if frames not in (0, 1, 6):
            raise ValueError("Expected zero, one or six frames")
        self.trajectory = trajectory
        # Initialize the single-frame branch first for a common seed convention.
        blocks = []
        for index, (before, after) in enumerate(zip([3, 32, 64, 128], [32, 64, 128, 128])):
            pooling = nn.AdaptiveAvgPool2d(1) if index == 3 else nn.MaxPool2d(2)
            blocks.append(nn.Sequential(nn.Conv2d(before, after, 3, padding=1),
                                        nn.BatchNorm2d(after), nn.ReLU(), pooling))
        encoder = nn.Sequential(*blocks, nn.Flatten(), nn.Linear(128, 128))
        self.history = nn.LSTM(input_size=5, hidden_size=128, num_layers=2,
                               dropout=.2, batch_first=True)
        self.normalize = nn.LayerNorm(128)
        self.output = nn.Sequential(nn.Linear(256, 256), nn.ReLU(), nn.Dropout(.2),
                                    nn.Linear(256, 15 if trajectory else 2))
        if frames == 6:
            encoder[0][0] = nn.Conv2d(18, 32, 3, padding=1)
        self.encoder = encoder.to(memory_format=torch.channels_last) if frames else None

    def forward(self, sequence, pixels):
        states, _ = self.history(sequence)
        numeric = self.normalize(states[:, -1])
        sky = self.encoder(pixels) if self.encoder is not None else torch.zeros_like(numeric)
        values = self.output(torch.cat((sky, numeric), dim=1)).float()
        if self.trajectory:
            return values
        return nn.functional.softplus(values).cumsum(dim=1)


def image_tensor(images, device, generator=None):
    """Input N x frames x H x W x 3. Each sequence shares a single RGB gain."""
    pixels = torch.as_tensor(images, device=device, dtype=torch.float32) / 255
    if generator is not None:
        size = len(pixels)
        gain = generator.uniform(.85, 1.15, (size, 3))
        gain *= generator.uniform(.9, 1.1, (size, 1))
        gain[generator.random(size) >= .5] = 1
        rgb = torch.as_tensor(gain, dtype=pixels.dtype, device=device)
        pixels = (pixels * rgb[:, None, None, None, :]).clamp(0, 1)
    return pixels.permute(0, 2, 3, 1, 4).flatten(3).permute(0, 3, 1, 2)


def fit_network(features, issue, images, frame_index, target, partitions,
                seed, augment, epochs, device):
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    shuffle = np.random.default_rng(seed)
    colors = np.random.default_rng(seed + 761)
    trajectory = target.ndim == 2
    model = ForecastNet(frame_index.shape[1], trajectory).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    scale = float(target[partitions["train"]].std())
    if not scale > 0:
        raise ValueError("Constant training target")
    response = torch.as_tensor(target / scale, dtype=torch.float32, device=device)
    levels = torch.tensor([.5, .9], device=device)
    mixed = device == "cuda" and torch.cuda.is_bf16_supported()

    def batches(indices):
        for start in range(0, len(indices), 256):
            yield indices[start:start + 256]

    def predict(indices):
        rows = issue[indices, None] + np.arange(-30, 1)
        series = torch.as_tensor(features[rows], device=device)
        sky = None
        if images is not None:
            generator = colors if augment and model.training else None
            sky = image_tensor(images[frame_index[indices]], device, generator)
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=mixed):
            return model(series, sky)

    def objective(indices):
        truth = response[indices]
        output = predict(indices)
        if trajectory:
            return nn.functional.mse_loss(output, truth)
        residual = truth[:, None] - output
        return torch.maximum(residual * levels, residual * (levels - 1)).mean()

    best_value = np.inf
    selection = partitions["selection"]
    for epoch in range(1, epochs + 1):
        model.train()
        for batch in batches(shuffle.permutation(partitions["train"])):
            optimizer.zero_grad(set_to_none=True)
            objective(batch).backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1, error_if_nonfinite=True)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            total = sum(len(b) * objective(b).item() for b in batches(selection))
        value = total / len(selection)
        if not np.isfinite(value):
            raise FloatingPointError("Non-finite selection loss")
        print(f"Epoch {epoch}: selection loss {value:.7f}", flush=True)
        if value < best_value:
            best_epoch, best_value = epoch, value
            best_state = deepcopy(model.state_dict())
        elif epoch - best_epoch >= 3:
            break
    model.load_state_dict(best_state)
    result = np.full((len(issue), 15 if trajectory else 2), np.nan)
    with torch.no_grad():
        for stage, rows in partitions.items():
            if stage == "train" or (not trajectory and stage in ("selection", "library")):
                continue
            for batch in batches(rows):
                result[batch] = predict(batch).cpu().numpy() * scale
    return result, best_epoch
