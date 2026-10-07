"""Frozen ResNet18 feature extraction.

The backbone is a pre-trained ResNet18 with its classification head replaced by
an identity, yielding 512-dimensional dense vectors. It is never trained: the
weights are frozen and the pass runs under `torch.no_grad()` in eval mode, so
this stage is a deterministic function of the images.

Runs on CUDA when available. If CUDA is unavailable the stage falls back to CPU
and records the fallback rather than failing — 10,000 forward passes is slow on
CPU but survivable as a one-off, and a hard failure here would block the whole
pipeline over a driver problem.
"""

from __future__ import annotations

import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from qml_colon.data.ingest import ImageRecord

STAGE = "features.extract"
STAGE_VERSION = "1"

EMBEDDING_DIM = 512
IMAGE_SIZE = 224  # canonical input for ImageNet-pretrained vision networks
DEFAULT_BATCH_SIZE = 128

# Windows DataLoader workers use `spawn`, which re-imports the entry module in
# each child. That costs seconds per worker and deadlocks outright when the
# entry point is not an importable module (a heredoc, a REPL). Measured on this
# workload it is also simply slower: 94.7 img/s at 0 workers versus 30.5 at 4.
# The GPU is not the bottleneck at 224x224 with a frozen ResNet18.
DEFAULT_NUM_WORKERS = 0 if sys.platform == "win32" else 4

# ImageNet normalisation. Required: the pretrained weights were trained under
# these statistics, and feeding raw [0, 1] tensors shifts every activation.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class _ImageDataset(Dataset):
    def __init__(self, records: list[ImageRecord]) -> None:
        from torchvision import transforms

        self.records = records
        self.transform = transforms.Compose(
            [
                transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        from PIL import Image

        record = self.records[index]
        with Image.open(record.path) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, index


def resolve_device(requested: str | None = None) -> tuple[torch.device, str]:
    """Pick the compute device and explain the choice.

    Returns the device and a human-readable note recorded in the manifest, so a
    silent CPU fallback is visible in the provenance rather than inferred from a
    slow run.
    """
    if requested:
        return torch.device(requested), f"explicitly requested {requested}"
    if torch.cuda.is_available():
        return torch.device("cuda"), f"cuda available: {torch.cuda.get_device_name(0)}"
    return torch.device("cpu"), (
        "CUDA unavailable (torch build is CPU-only or no driver); "
        "falling back to CPU. See docs/cuda-setup.md."
    )


def build_backbone(device: torch.device):
    """Pre-trained ResNet18 with the classification head removed."""
    from torchvision.models import ResNet18_Weights, resnet18

    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = torch.nn.Identity()  # 512-d penultimate features
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model.to(device)


def extract_embeddings(
    records: list[ImageRecord],
    batch_size: int = DEFAULT_BATCH_SIZE,
    device: str | None = None,
    num_workers: int | None = None,
    progress: bool = True,
) -> dict[str, np.ndarray]:
    """Extract 512-d embeddings keyed by image key.

    Results are keyed rather than positional so downstream stages cannot depend
    on batch ordering.
    """
    array, keys, _ = extract_embedding_matrix(
        records,
        batch_size=batch_size,
        device=device,
        num_workers=num_workers,
        progress=progress,
    )
    return {key: array[i] for i, key in enumerate(keys)}


def extract_embedding_matrix(
    records: list[ImageRecord],
    batch_size: int = DEFAULT_BATCH_SIZE,
    device: str | None = None,
    num_workers: int | None = None,
    progress: bool = True,
) -> tuple[np.ndarray, list[str], dict]:
    """Extract embeddings as a matrix in `records` order.

    Returns (embeddings, keys, info) where info describes the device and the
    backbone, for the run manifest.
    """
    num_workers = DEFAULT_NUM_WORKERS if num_workers is None else num_workers
    torch_device, device_note = resolve_device(device)
    model = build_backbone(torch_device)

    dataset = _ImageDataset(records)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,  # order must match `records`
        num_workers=num_workers,
        pin_memory=(torch_device.type == "cuda"),
    )

    embeddings = np.empty((len(records), EMBEDDING_DIM), dtype=np.float32)
    done = 0
    with torch.no_grad():
        for batch, indices in loader:
            batch = batch.to(torch_device, non_blocking=True)
            output = model(batch).detach().cpu().numpy().astype(np.float32)
            embeddings[indices.numpy()] = output
            done += len(indices)
            if progress and (done % (batch_size * 8) == 0 or done == len(records)):
                print(f"      {done}/{len(records)} images", flush=True)

    info = {
        "backbone": "resnet18",
        "weights": "IMAGENET1K_V1",
        "head": "torch.nn.Identity",
        "embedding_dim": EMBEDDING_DIM,
        "image_size": IMAGE_SIZE,
        "normalisation": {"mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD)},
        "device": str(torch_device),
        "device_note": device_note,
        "batch_size": batch_size,
        "frozen": True,
    }
    return embeddings, [r.key for r in records], info
