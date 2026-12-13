# KronEmbed

Code for training and evaluating node embeddings for kronecker graphs

Requires Python 3.11 or newer. Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

For GPU use, install a CUDA-enabled PyTorch build first:
https://pytorch.org/get-started/locally/

The supplied core matrices and metadata for the matrices are in the data folder.
Training and evaluation setting are in settings.json.

Jobs 0–3 train stochastic 3x3, deterministic 3x3,
stochastic 2x2, and deterministic 2x2 models, respectively.
Use `e1d` when evaluating deterministic weights.

Train the stochastic 3x3 model, evaluate, and plot the five regimes:

```bash
python train.py --job 0 --weights kron_3x3.pt
python eval_kron.py --mode e1s --core-size 3 --weights kron_3x3.pt --output-dir results_stable
python graphs.py --mode e1s --core-size 3 --results-dir results_stable
```

Training saves the weights with the lowest validation loss.
Defaults are 40 epochs, 4000 steps per epoch and seed = 0.

Evaluation saves CSV files in `results/`. Figures go in `plots/`.
The default stochastic graph shows calibrated MSE.
Use `--metric raw_mse_log` to plot uncalibrated error.

Use a fresh evaluation output directory when changing weights,
data, or sampling settings.
