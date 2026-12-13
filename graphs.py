import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd


def plot_regimes(data, mode, core_size, regimes, metric, output_dir):
    size_label = f"{core_size}x{core_size}"
    values = data[
        (data["mode"] == mode) & (data["cs_label"] == size_label)
        & (data["method"] == "kronembed") & (data["metric"] == metric)
        & data["regime"].isin(regimes)
    ]
    if values.empty:
        raise ValueError(f"No {metric} results for {mode} {size_label}")
    if np.isinf(values["value"].to_numpy()).any():
        raise ValueError(f"Infinite {metric} results for {mode} {size_label}")
    if metric == "time" and (values["value"] <= 0).any():
        raise ValueError("Timing results must be positive for a logarithmic axis")
    stats = values.groupby(["regime", "k"])["value"].agg(["mean", "std"]).reset_index()
    labels = {
        "mse": "Calibrated log-probability MSE", "mae": "Calibrated log-probability MAE",
        "rho": "Spearman correlation", "auc": "AUC-ROC", "acc": "Accuracy", "time": "Time (s)",
        "raw_mae_log": "Raw log-probability MAE", "raw_mse_log": "Raw log-probability MSE",
        "raw_mae_prob": "Raw probability MAE", "raw_mse_prob": "Raw probability MSE",
    }
    colors = plt.get_cmap("tab10")
    markers = ("o", "s", "D", "^", "p")
    fig, ax = plt.subplots(figsize=(5, 3.2))
    plotted_regimes = 0
    for index, regime in enumerate(regimes):
        group = stats[stats["regime"] == regime].dropna(subset=["mean"])
        if group.empty:
            print(f"Skipping regime '{regime}': no finite {metric} results")
            continue
        k = group["k"].to_numpy()
        mean = group["mean"].to_numpy()
        std = group["std"].fillna(0).to_numpy()
        low, high = mean - std, mean + std
        if metric in ("auc", "acc"):
            mean = np.clip(mean, 0, 1)
            low, high = np.clip(low, 0, 1), np.clip(high, 0, 1)
        elif metric == "rho":
            low, high = np.clip(low, -1, 1), np.clip(high, -1, 1)
        else:
            low = np.maximum(low, 0)
        color = colors(index % 10)
        ax.plot(
            k, mean, label=regime.replace("_", " ").title(), color=color,
            marker=markers[index % len(markers)], markersize=3, linewidth=1.2,
        )
        plotted_regimes += 1
        if metric != "time":
            ax.fill_between(k, low, high, color=color, alpha=0.12)
    if not plotted_regimes:
        plt.close(fig)
        raise ValueError(f"No finite {metric} results for {mode} {size_label}")
    ax.set_xlabel("Kronecker depth (k)")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylabel(labels[metric])
    ax.set_title(f"KronEmbed {'stochastic' if mode == 'e1s' else 'deterministic'}, {size_label}")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    if metric == "time":
        ax.set_yscale("log")
    fig.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"kronembed_regimes_{mode}_{size_label}_{metric}.pdf"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--settings", type=Path, default=root / "settings.json")
    parser.add_argument("--mode", choices=["e1s", "e1d", "both"], default="both")
    parser.add_argument("--core-size", type=int, choices=[2, 3])
    parser.add_argument("--metric", choices=[
        "mse", "mae", "rho", "auc", "acc", "time",
        "raw_mae_log", "raw_mse_log", "raw_mae_prob", "raw_mse_prob",
    ])
    parser.add_argument("--results-dir", type=Path, default=root / "results")
    parser.add_argument("--output-dir", type=Path, default=root / "plots")
    args = parser.parse_args()
    with args.settings.open() as f:
        regimes = json.load(f)["regimes"]
    if not regimes or len(set(regimes)) != len(regimes):
        parser.error("regimes must be a nonempty list without duplicates")
    modes = ["e1d", "e1s"] if args.mode == "both" else [args.mode]
    sizes = [args.core_size] if args.core_size else [3, 2]
    plotted = 0
    for mode in modes:
        metric = args.metric or ("mse" if mode == "e1s" else "auc")
        allowed = (
            "mse", "mae", "rho", "time", "raw_mae_log", "raw_mse_log",
            "raw_mae_prob", "raw_mse_prob",
        ) if mode == "e1s" else ("auc", "acc", "time")
        if metric not in allowed:
            parser.error(f"{metric} is not available for {mode}; select a single --mode")
        for core_size in sizes:
            path = args.results_dir / mode / f"kronembed_{core_size}x{core_size}.csv"
            if not path.exists():
                if args.mode != "both" and args.core_size is not None:
                    raise FileNotFoundError(path)
                print(f"Skipping missing results: {path}")
                continue
            plot_regimes(pd.read_csv(path), mode, core_size, regimes, metric, args.output_dir)
            plotted += 1
    if not plotted:
        parser.error("no results found; run eval_kron.py first")


if __name__ == "__main__":
    main()
