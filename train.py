import argparse
import json
import time
from pathlib import Path
import torch
from torch import optim
from data import load_cores, sample_cores
from loss import calc_universal_loss
from model import ModelConfig, KroneckerNodeMLP


def get_batch_size(k, core_size, is_stoch, sampling_settings):
    suffix = "stoch" if is_stoch else "det"
    max_pairs = sampling_settings[f"max_pairs_{suffix}"]
    budget = sampling_settings[f"budget_{suffix}"]
    num_pairs = min(max_pairs, core_size ** k) * 3
    batch_size = max(4, int(budget / (num_pairs * k)))
    return min(32, batch_size)

def split_training_cores(data_dir, core_size):
    cores = load_cores(data_dir, "train", core_size)

    if len(cores) < 2:
        raise ValueError("At least two cores are required.")

    generator = torch.Generator().manual_seed(12345)
    order = torch.randperm(len(cores), generator=generator)

    n_validation = min(200, max(1, len(cores) // 100))
    validation_indices = order[:n_validation]
    training_indices = order[n_validation:]

    training_cores = cores[training_indices]
    validation_cores = cores[validation_indices]

    print(
        f"{core_size}x{core_size}: "
        f"{len(training_cores):,} training cores, "
        f"{len(validation_cores):,} validation cores"
    )

    return training_cores, validation_cores


@torch.no_grad()
def evaluate(model, model_config, settings, device, is_stoch, validation_cores):
    model.eval()
    total_loss = 0.0
    num_batches = 0
    if is_stoch and (validation_cores is None or not len(validation_cores)):
        raise ValueError("Stochastic validation requires held-out cores")

    for k in range(model_config.min_iters, model_config.max_iters + 1):
        batch_size = get_batch_size(
            k, model_config.core_size, is_stoch, settings["sampling"]
        )
        if is_stoch:
            batches = (
                validation_cores[start:start + batch_size]
                for start in range(0, len(validation_cores), batch_size)
            )
        else:
            torch.manual_seed(900000000 + k * 100000)
            batches = [sample_cores(model_config.core_size, batch_size, device)]
        for batch_index, cores in enumerate(batches):
            if is_stoch:
                start = batch_index * batch_size
                torch.manual_seed(900000000 + k * 100000 + start)

            k_tensor = torch.full(
                (len(cores),), k, dtype=torch.float32, device=device
            )
            loss = calc_universal_loss(model, cores, k_tensor, k, is_stoch, settings)
            total_loss += loss.item()
            num_batches += 1
    if not num_batches:
        raise ValueError("Validation contains no batches")
    return total_loss / num_batches


def train(model, model_config, settings, data_dir, weights_path, device, job, seed):
    is_stoch = job["is_stoch"]
    epochs = settings["training"]["epochs"]
    steps_per_epoch = settings["training"]["steps_per_epoch"]
    optimizer = optim.Adam(
        model.parameters(), lr=2e-4 if is_stoch else 5e-4,
        fused=device.type == "cuda",
    )
    total_steps = epochs * steps_per_epoch
    warmup = 0.1 if total_steps > 10 else 0.3
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=1e-3 if is_stoch else 5e-4,
        total_steps=total_steps, pct_start=warmup,
    )
    weights_path.parent.mkdir(parents=True, exist_ok=True)

    train_cores = None
    validation_cores = None
    if is_stoch:
        train_cores, validation_cores = split_training_cores(data_dir, model_config.core_size)
        train_cores = train_cores.to(device)
        validation_cores = validation_cores.to(device)
    best_loss = float("inf")
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        start = time.time()
        progress = epoch / max(1, epochs - 1)
        alpha = 0.5 + 0.2 * progress
        beta = 0.5 - 0.2 * progress
        for step in range(steps_per_epoch):
            torch.manual_seed(seed + epoch * steps_per_epoch + step)
            k = int(torch.randint(model_config.min_iters, model_config.max_iters + 1, (1,)))
            batch_size = get_batch_size(k, model_config.core_size, is_stoch, settings["sampling"])
            cores = sample_cores(model_config.core_size, batch_size, device, train_cores)
            k_tensor = torch.full((batch_size,), k, dtype=torch.float32, device=device)
            optimizer.zero_grad(set_to_none=True)
            loss = calc_universal_loss(
                model, cores, k_tensor, k, is_stoch, settings, alpha=alpha, beta=beta
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()
        validation_loss = evaluate(
            model, model_config, settings, device, is_stoch, validation_cores
        )
        print(
            f"{job['model_name']} epoch={epoch + 1}/{epochs} "
            f"train={total_loss / steps_per_epoch:.4f} val={validation_loss:.6f} "
            f"time={time.time() - start:.1f}s"
        )
        if validation_loss < best_loss:
            best_loss = validation_loss
            torch.save(model.state_dict(), weights_path)
            print(f"Saved {weights_path}")


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--settings", type=Path, default=root / "settings.json")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--job", type=int, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--steps-per-epoch", type=int)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    with args.settings.open() as f:
        settings = json.load(f)
    if args.epochs is not None:
        settings["training"]["epochs"] = args.epochs
    if args.steps_per_epoch is not None:
        settings["training"]["steps_per_epoch"] = args.steps_per_epoch
    if settings["training"]["epochs"] < 1 or settings["training"]["steps_per_epoch"] < 1:
        parser.error("epochs and steps-per-epoch must be positive")
    if not 0 <= args.job < len(settings["jobs"]):
        parser.error("job index is outside the configured jobs")
    if args.gpu < 0 or (torch.cuda.is_available() and args.gpu >= torch.cuda.device_count()):
        parser.error("invalid GPU index")
    settings_dir = args.settings.resolve().parent
    data_dir = args.data_dir or settings_dir / settings["data_dir"]
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    job = settings["jobs"][args.job]
    torch.manual_seed(args.seed)
    model_config = ModelConfig(
        core_size=job["core_size"], min_iters=job["min_iters"], max_iters=job["max_iters"]
    )
    model = KroneckerNodeMLP(model_config).to(device)
    train(model, model_config, settings, data_dir, args.weights, device, job, args.seed)


if __name__ == "__main__":
    main()
