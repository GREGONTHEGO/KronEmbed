import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import torch

from data import load_cores
from eval_common import (
    eval_metrics_det, eval_metrics_stoch, generate_eval_pairs, ground_truth,
    load_done, make_k_list, pair_seed, raw_stochastic_errors, save_rows,
)
from model import ModelConfig, KroneckerNodeMLP
from predict import deterministic_probs, stochastic_log_probs
from sample import forward_and_split


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_run_metadata(csv_path, mode, core_size, weights, settings, data_dir):
    suffix = "" if core_size == 3 else "_2x2"
    metadata = {
        "version": 1,
        "mode": mode,
        "core_size": core_size,
        "evaluation": settings["evaluation"],
        "regimes": settings["regimes"],
        "weights_sha256": file_digest(weights),
        "cores_sha256": file_digest(Path(data_dir) / f"test_cores{suffix}.pt"),
        "labels_sha256": file_digest(Path(data_dir) / f"meta{suffix}.pt"),
    }
    metadata_path = csv_path.with_suffix(".json")
    if metadata_path.exists():
        with metadata_path.open() as f:
            previous = json.load(f)
        if previous != metadata:
            raise ValueError("Evaluation inputs changed; use a fresh --output-dir")
    elif csv_path.exists() and csv_path.stat().st_size:
        raise ValueError("Existing results have no run metadata; use a fresh --output-dir")
    else:
        with metadata_path.open("w") as f:
            json.dump(metadata, f, indent=2)
            f.write("\n")


def load_model(path, device):
    state = torch.load(path, map_location=device, weights_only=True)
    model_config = ModelConfig(
        core_size=state["src_digit_emb.weight"].shape[0],
        embed_dim=state["iter_proj.0.weight"].shape[0],
    )
    model = KroneckerNodeMLP(model_config).to(device)
    model.load_state_dict(state)
    model.eval()
    return model


@torch.no_grad()
def predict_pairs(model, core, k, u_digits, v_digits, mode, device):
    core_tensor = torch.tensor(core, dtype=torch.float32, device=device)[None]
    k_tensor = torch.tensor([k], dtype=torch.float32, device=device)
    u_digits = torch.as_tensor(u_digits, dtype=torch.long, device=device)[None]
    v_digits = torch.as_tensor(v_digits, dtype=torch.long, device=device)[None]
    emb_u, emb_v, _, _, _, _ = forward_and_split(
        model, core_tensor, k_tensor, u_digits, v_digits
    )
    half_dim = emb_u.size(-1) // 2
    src = emb_u[0, :, :half_dim]
    tgt = emb_v[0, :, half_dim:]
    if mode == "e1s":
        context = model.get_ctx(core_tensor, k_tensor)
        src = model.src_stoch_proj(src, context)
        tgt = model.tgt_stoch_proj(tgt, context)
        scores = stochastic_log_probs(model, src, tgt, k)
    else:
        src = model.src_proj(src)
        tgt = model.tgt_proj(tgt)
        scores = deterministic_probs(src, tgt, model.logit_scale)
    return scores.cpu().numpy()


def evaluate(mode, core_size, weights, settings, data_dir, output_dir, device):
    model = load_model(weights, device)
    if model.model_config.core_size != core_size:
        raise ValueError("Model core size does not match --core-size")
    cores_by_regime = load_cores(data_dir, "test", core_size, settings["regimes"])
    evaluation = settings["evaluation"]
    k_values = make_k_list(
        evaluation["min_k"], evaluation["max_k"], evaluation["fine_until"]
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    size_label = f"{core_size}x{core_size}"
    csv_path = output_dir / f"kronembed_{size_label}.csv"
    check_run_metadata(csv_path, mode, core_size, weights, settings, data_dir)
    done = load_done(csv_path)
    metric_names = (
        "rho", "mae", "mse", "raw_mae_log", "raw_mse_log",
        "raw_mae_prob", "raw_mse_prob", "time",
    ) if mode == "e1s" else ("auc", "acc", "time")
    print(f"{mode} {size_label}: {weights}")

    for regime, cores in cores_by_regime.items():
        for k in k_values:
            for run in range(evaluation["runs"]):
                if all((regime, k, run, name) in done for name in metric_names):
                    continue
                rows = []
                core = cores[run % len(cores)].numpy()
                if mode == "e1d":
                    core = (core >= 0.5).astype(np.float32)
                u_digits, v_digits = generate_eval_pairs(
                    core, k, evaluation["pairs_per_group"], pair_seed(run, k, regime)
                )
                truth = ground_truth(core, u_digits, v_digits, mode)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                start = time.perf_counter()
                scores = predict_pairs(model, core, k, u_digits, v_digits, mode, device)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                elapsed = time.perf_counter() - start
                if not len(scores) or not np.all(np.isfinite(scores)):
                    raise ValueError(f"Invalid predictions for {regime} k={k} run={run}")
                if mode == "e1s":
                    rho, mae, mse = eval_metrics_stoch(truth, scores)
                    metrics = {"rho": rho, "mae": mae, "mse": mse, "time": elapsed}
                    metrics.update(raw_stochastic_errors(truth, scores))
                    result = f"mse={mse:.4f}"
                else:
                    auc, accuracy = eval_metrics_det(truth, scores)
                    metrics = {"auc": auc, "acc": accuracy, "time": elapsed}
                    result = f"auc={auc:.4f}"
                for metric, value in metrics.items():
                    if (regime, k, run, metric) not in done:
                        rows.append({
                            "mode": mode, "cs_label": size_label, "regime": regime,
                            "k": k, "n_nodes": core_size ** k, "method": "kronembed",
                            "run": run, "metric": metric, "value": value,
                        })
                print(f"{regime} k={k} run={run} {result} time={elapsed:.3f}s")
                save_rows(csv_path, rows)
    print(f"Saved {csv_path}")


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--settings", type=Path, default=root / "settings.json")
    parser.add_argument("--mode", choices=["e1s", "e1d"], required=True)
    parser.add_argument("--core-size", type=int, choices=[2, 3], required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=root / "results")
    parser.add_argument("--runs", type=int)
    parser.add_argument("--pairs", type=int)
    parser.add_argument("--max-k", type=int)
    args = parser.parse_args()
    with args.settings.open() as f:
        settings = json.load(f)
    for name, value in (("runs", args.runs), ("pairs_per_group", args.pairs), ("max_k", args.max_k)):
        if value is not None:
            settings["evaluation"][name] = value
    evaluation = settings["evaluation"]
    if evaluation["runs"] < 1 or evaluation["pairs_per_group"] < 1:
        parser.error("runs and pairs must be positive")
    if not 1 <= evaluation["min_k"] <= evaluation["max_k"] or evaluation["fine_until"] < evaluation["min_k"]:
        parser.error("invalid evaluation k range")
    if not settings["regimes"] or len(set(settings["regimes"])) != len(settings["regimes"]):
        parser.error("regimes must be a nonempty list without duplicates")
    settings_dir = args.settings.resolve().parent
    data_dir = args.data_dir or settings_dir / settings["data_dir"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not args.weights.is_file():
        raise FileNotFoundError(args.weights)
    evaluate(
        args.mode, args.core_size, args.weights, settings, data_dir,
        args.output_dir / args.mode, device,
    )


if __name__ == "__main__":
    main()
