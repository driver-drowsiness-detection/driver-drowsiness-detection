"""Train a compact RGB eye model or a matched grayscale control on public pairs."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from marvel.cognition.cnn_architecture import EyeCNN, RGBEyeCNN
from marvel.training.transforms import PREPROCESS, RGB_PREPROCESS
from prepare_rgb import SUBJECTS, digest


def load_sources(folder, split, device):
    manifest = json.loads((folder / "manifest.json").read_text())
    if split not in SUBJECTS or manifest["subjects"][split] != list(SUBJECTS[split]):
        raise ValueError("Unexpected subject split")
    for source in ["cew"] + [f"s{s:03d}" for s in SUBJECTS[split]]:
        path = folder / f"{split}_{source}.npz"
        if digest(path) != manifest["sha256"][path.name]:
            raise ValueError("RGB cache changed")
        with np.load(path, allow_pickle=False) as cache:
            images = torch.from_numpy(cache["rgb"]).to(device)
            labels = torch.from_numpy(cache["labels"]).to(device)
        if images.shape != (len(labels), 2, 32, 64, 3) or set(labels.tolist()) != {0, 1}:
            raise ValueError(f"Invalid image shape or missing class for {source}")
        yield source, images.flatten(0, 1).permute(0, 3, 1, 2), labels.repeat_interleave(2).float()


def augment(x):
    """Mild pose, scale, crop, blur and sensor noise variation on training batches."""
    n = len(x)
    rand = torch.rand(n, 6, device=x.device)
    theta = (rand[:, 0] - .5) * .28
    scale = .84 + .32 * rand[:, 1]
    flip = torch.where(rand[:, 2] < .5, 1., -1.)
    c, s = theta.cos() * scale, theta.sin() * scale
    matrix = torch.stack((c * flip, -s / 2, (rand[:, 3] - .5) * .19,
                          2 * s * flip, c, (rand[:, 4] - .5) * .24), dim=1)
    grid = F.affine_grid(matrix.view(n, 2, 3), x.shape, align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="reflection", align_corners=False)
    blur = F.avg_pool2d(x, 3, stride=1, padding=1, count_include_pad=False)
    x = torch.where(rand[:, 5, None, None, None] < .28, blur, x)
    jitter = torch.rand(n, 3, 1, 1, device=x.device)
    x = x * (.7 + .6 * jitter[:, :1]) + (jitter[:, 1:2] - .5) * 40
    return (x + torch.randn_like(x) * jitter[:, 2:] * 6).clamp(0, 255)


def transform(x, rgb):
    x = x.float()
    if not rgb:
        return (.299 * x[:, :1] + .587 * x[:, 1:2] + .114 * x[:, 2:]) / 255
    centered = x - x.mean((2, 3), keepdim=True)
    std = centered.square().mean((2, 3), keepdim=True).sqrt()
    return centered / std.clamp_min(RGB_PREPROCESS["min_std_pixels"])


@torch.inference_mode()
def validate(model, sources, rgb):
    model.eval()
    scores = {}
    for name, images, labels in sources:
        logits = torch.cat([model(transform(batch, rgb)) for batch in images.split(256)])
        losses = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
        # Validation blinks are rare. Weight each class equally within each source.
        scores[name] = float((losses[labels == 1].mean() + losses[labels == 0].mean()) / 2)
    rt = np.mean([v for name, v in scores.items() if name != "cew"])
    return float((scores["cew"] + rt) / 2), scores


def train(folder, output, device, epochs, rgb):
    history_path = Path(str(output) + ".history.json")
    if output.exists() or history_path.exists():
        raise FileExistsError("Use a fresh checkpoint name")
    if epochs < 1:
        raise ValueError("Positive epochs required")
    torch.manual_seed(73)
    model = (RGBEyeCNN() if rgb else EyeCNN()).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=.0001)
    train_sources = list(load_sources(folder, "train", device))
    validation = list(load_sources(folder, "validation", device))
    # Stratify by dataset and class, then draw uniformly across RT subjects.
    pools = {(name, label): images[labels == label] for name, images, labels in train_sources
             for label in (0, 1)}
    names = [name for name, _, _ in train_sources if name != "cew"]
    del train_sources
    y = torch.tensor([0., 1., 0., 1.], device=device).repeat_interleave(32)
    history, best = [], float("inf")
    output.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.
        for step in range(128):
            rt = names[(epoch + step) % len(names)]
            batch = []
            for domain in ("cew", rt):
                for label in (0, 1):
                    pool = pools[domain, label]
                    batch.append(pool[torch.randint(len(pool), (32,), device=device)])
            images = transform(augment(torch.cat(batch).float()), rgb)
            optimizer.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(images), y)
            loss.backward()
            optimizer.step()
            total += loss.detach()
        schedule.step()
        value, scores = validate(model, validation, rgb)
        row = dict(epoch=epoch, train_loss=float(total / 128), validation_loss=value, by_source=scores)
        if not np.isfinite([row["train_loss"], value]).all():
            raise ValueError("Nonfinite loss")
        history.append(row)
        if value < best:
            best = value
            torch.save(dict(state_dict={k: v.cpu() for k, v in model.state_dict().items()},
                            preprocess=RGB_PREPROCESS if rgb else PREPROCESS, epoch=epoch,
                            class_map={"open": 0, "closed": 1}, seed=73,
                            public_cache_sha256=digest(folder / "manifest.json"),
                            sources=["CEW", "RT-BENE"], validation_loss=value), output)
        print(json.dumps(row), flush=True)
    history_path.write_text(json.dumps(history, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--control", action="store_true")
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--epochs", default=24, type=int)
    args = parser.parse_args()
    train(args.cache, args.output, args.device, args.epochs, not args.control)
