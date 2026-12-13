import csv
import zlib
from pathlib import Path
import numpy as np
import torch
from numpy.polynomial.polynomial import polyfit
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, roc_auc_score
from sample import sample_digit_pairs

def make_k_list(min_k, max_k, fine_until):
    fine = list(range(min_k, min(fine_until, max_k) + 1))
    coarse = list(range(max(min_k, fine_until + 2), max_k + 1, 2))
    return fine + coarse

def pair_seed(run, k, regime):
    return 1000 * run + k + zlib.crc32(regime.encode('utf-8')) % 10_000


def generate_eval_pairs(core, k, num_pairs, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    core_tensor = torch.tensor(core, dtype=torch.float32)[None]
    u_digits, v_digits = sample_digit_pairs(
        core_tensor, k, num_pairs, torch.device("cpu")
    )
    return u_digits[0].numpy(), v_digits[0].numpy()


def ground_truth(core, u_digits, v_digits, mode):
    if mode == "e1s":
        log_core = np.log(np.clip(core, 1e-9, 1.0))
        values = np.zeros(len(u_digits), dtype=np.float64)
        for digit in range(u_digits.shape[1]):
            values += log_core[u_digits[:, digit], v_digits[:, digit]]
        return values.astype(np.float32)

    core = (core >= 0.5).astype(np.float32)
    values = np.ones(len(u_digits), dtype=np.float32)
    for digit in range(u_digits.shape[1]):
        values *= core[u_digits[:, digit], v_digits[:, digit]]
    return values


def eval_metrics_stoch(truth, scores):
    if len(np.unique(truth)) <= 1 or len(np.unique(scores)) <= 1:
        return float("nan"), float("nan"), float("nan")
    rho = float(spearmanr(truth, scores)[0])
    intercept, slope = polyfit(scores, truth, 1)
    calibrated = intercept + slope * scores
    mae = float(np.mean(np.abs(calibrated - truth)))
    mse = float(np.mean((calibrated - truth) ** 2))
    return rho, mae, mse


def raw_stochastic_errors(truth, scores):
    target = np.asarray(truth, dtype=np.float64)
    prediction = np.asarray(scores, dtype=np.float64)
    if not np.all(np.isfinite(prediction)):
        raise ValueError("Nonfinite log predictions")
    log_error = prediction - target
    probability_error = np.exp(prediction) - np.exp(target)
    return {
        "raw_mae_log": float(np.mean(np.abs(log_error))),
        "raw_mse_log": float(np.mean(log_error ** 2)),
        "raw_mae_prob": float(np.mean(np.abs(probability_error))),
        "raw_mse_prob": float(np.mean(probability_error ** 2)),
    }


def eval_metrics_det(truth, scores):
    accuracy = float(accuracy_score(truth, scores > 0.5))
    if len(np.unique(truth)) < 2:
        return float("nan"), accuracy
    return float(roc_auc_score(truth, scores)), accuracy


def load_done(path):
    if not Path(path).exists():
        return set()
    with Path(path).open(newline="") as f:
        return {
            (row["regime"], int(row["k"]), int(row["run"]), row["metric"])
            for row in csv.DictReader(f)
        }


def save_rows(path, rows):
    if not rows:
        return
    path = Path(path)
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        if write_header:
            writer.writeheader()
        writer.writerows(rows)
