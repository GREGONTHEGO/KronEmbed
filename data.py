from pathlib import Path
import torch


def load_cores(data_dir, split, core_size, regimes=None):
    if split not in ("train", "test"):
        raise ValueError("split must be 'train' or 'test'")
    if core_size not in (2, 3):
        raise ValueError("core_size must be 2 or 3")

    suffix = "" if core_size == 3 else f"_{core_size}x{core_size}"
    data_dir = Path(data_dir)
    cores = torch.load(
        data_dir / f"{split}_cores{suffix}.pt",
        map_location="cpu",
        weights_only=True,
    )
    if regimes is None:
        return cores

    metadata = torch.load(
        data_dir / f"meta{suffix}.pt", map_location="cpu", weights_only=True
    )
    labels = metadata[f"{split}_labels"]
    if len(labels) != len(cores):
        raise ValueError(f"{split} labels and core matrices have different lengths")

    grouped = {}
    for regime in regimes:
        indices = [i for i, label in enumerate(labels) if label == regime]
        if not indices:
            raise ValueError(f"No {split} cores found for regime '{regime}'")
        grouped[regime] = cores[indices]
    return grouped


def sample_cores(core_size, batch_size, device, cores=None):
    if cores is not None:
        indices = torch.randint(len(cores), (batch_size,))
        return cores[indices]
    return torch.randint(
        0, 2, (batch_size, core_size, core_size), dtype=torch.float32, device=device
    )
