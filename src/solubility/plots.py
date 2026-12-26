"""Figures for the report. Every figure is generated from files in ``results/`` (no manual numbers)."""
from __future__ import annotations

import json
import logging

import matplotlib

matplotlib.use("Agg")  # headless backend
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .analysis import FEATURE_ORDER, load_results  # noqa: E402
from .config import resolve  # noqa: E402
from .data import load_clean  # noqa: E402
from .features import descriptor_matrix  # noqa: E402
from .metrics import r2, rmse  # noqa: E402
from .utils import ensure_dir  # noqa: E402

log = logging.getLogger("solubility")

# Colour-blind-safe palette (Okabe-Ito): one colour per model, used consistently in every figure.
COLORS = {"RF": "#0072B2", "MLP": "#D55E00", "GNN": "#009E73"}
GREY = "#6b6b6b"
FEATURE_LABELS = {"ecfp": "ECFP", "desc": "Descriptors", "ecfp+desc": "ECFP + desc.", "graph": "Graph"}

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "figure.dpi": 120,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    }
)


def _fig_dir(cfg: dict):
    return ensure_dir(resolve(cfg["output_dir"]) / "figures")


def fig_data_overview(cfg: dict) -> None:
    """Target distribution and the relationship between a simple descriptor (logP) and log S."""
    df = load_clean(cfg)
    y = df["y"].to_numpy()
    logp = descriptor_matrix(df["smiles"].tolist())[:, 1]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    ax[0].hist(y, bins=40, color=GREY, edgecolor="white")
    ax[0].axvline(y.mean(), color="black", lw=1, ls="--")
    ax[0].set(xlabel="Measured log S (mol/L)", ylabel="Number of molecules", title="Target distribution")
    ax[0].text(0.03, 0.93, f"n = {len(y)}\nmean = {y.mean():.2f}, sd = {y.std(ddof=1):.2f}",
               transform=ax[0].transAxes, va="top", fontsize=9)
    ax[1].scatter(logp, y, s=8, alpha=0.5, color=GREY, edgecolor="none")
    r = np.corrcoef(logp, y)[0, 1]
    ax[1].set(xlabel="Crippen logP (RDKit)", ylabel="Measured log S (mol/L)", title="Lipophilicity vs. solubility")
    ax[1].text(0.97, 0.93, f"Pearson r = {r:.2f}", transform=ax[1].transAxes, ha="right", va="top", fontsize=9)
    fig.tight_layout()
    fig.savefig(_fig_dir(cfg) / "fig1_data_overview.png")
    plt.close(fig)


def fig_learning_curves(cfg: dict, split: str = "random") -> None:
    """Training and validation loss per epoch (seed 0) with the early-stopping epoch marked."""
    hist_dir = resolve(cfg["output_dir"]) / "histories"
    panels = [(m, f) for m, f in (("MLP", "ecfp"), ("GNN", "graph")) if (hist_dir / f"{split}_seed0_{m}_{f}.json").exists()]
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(4.8 * len(panels), 3.6), squeeze=False)
    for ax, (model, feat) in zip(axes[0], panels):
        h = json.load(open(hist_dir / f"{split}_seed0_{model}_{feat}.json"))
        epochs = np.arange(1, len(h["train_loss"]) + 1)
        ax.plot(epochs, h["train_loss"], color=COLORS[model], lw=1.6, label="Training")
        ax.plot(epochs, h["val_loss"], color=COLORS[model], lw=1.6, ls="--", label="Validation")
        ax.axvline(h["best_epoch"] + 1, color=GREY, lw=1, ls=":")
        ax.set(yscale="log", xlabel="Epoch", ylabel="MSE (standardised log S)", title=f"{model} learning curves")
        ax.text(h["best_epoch"] + 1, ax.get_ylim()[1], " best epoch", color=GREY, fontsize=8, va="top")
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(_fig_dir(cfg) / "fig2_learning_curves.png")
    plt.close(fig)


def fig_pred_vs_actual(cfg: dict) -> None:
    """Predicted vs measured log S on the test set (seed 0) for each model and split."""
    pred_dir = resolve(cfg["output_dir"]) / "predictions"
    models = [("RF", "ecfp"), ("MLP", "ecfp"), ("GNN", "graph")]
    splits = ["random", "scaffold"]
    models = [m for m in models if any((pred_dir / f"{s}_seed0_{m[0]}_{m[1]}.csv").exists() for s in splits)]
    if not models:
        return
    fig, axes = plt.subplots(len(splits), len(models), figsize=(3.7 * len(models), 3.7 * len(splits)), squeeze=False)
    lo, hi = -11.5, 2.5
    for i, split in enumerate(splits):
        for j, (model, feat) in enumerate(models):
            ax = axes[i][j]
            path = pred_dir / f"{split}_seed0_{model}_{feat}.csv"
            if not path.exists():
                ax.axis("off")
                continue
            t = pd.read_csv(path)
            ax.scatter(t["y_true"], t["y_pred"], s=14, alpha=0.7, color=COLORS[model], edgecolor="none")
            ax.plot([lo, hi], [lo, hi], color="black", lw=0.8)
            ax.set(xlim=(lo, hi), ylim=(lo, hi), aspect="equal")
            ax.set_title(f"{model} - {split} split")
            ax.text(0.04, 0.95, f"RMSE {rmse(t['y_true'], t['y_pred']):.2f}\nR$^2$ {r2(t['y_true'], t['y_pred']):.2f}",
                    transform=ax.transAxes, va="top", fontsize=9)
            if i == len(splits) - 1:
                ax.set_xlabel("Measured log S")
            if j == 0:
                ax.set_ylabel("Predicted log S")
    fig.tight_layout()
    fig.savefig(_fig_dir(cfg) / "fig3_predicted_vs_actual.png")
    plt.close(fig)


def fig_model_comparison(cfg: dict) -> None:
    """Test RMSE (mean +/- sd over seeds, individual seeds as dots) by representation and model."""
    df = load_results(cfg)
    if df.empty:
        return
    splits = [s for s in ("random", "scaffold") if s in set(df["split"])]
    fig, axes = plt.subplots(1, len(splits), figsize=(5.4 * len(splits), 3.8), sharey=True, squeeze=False)
    feats = [f for f in FEATURE_ORDER if f in set(df["features"])]
    models = ("RF", "MLP", "GNN")
    for ax, split in zip(axes[0], splits):
        d = df[df["split"] == split]
        width, rng = 0.26, np.random.RandomState(0)
        legend_done: set[str] = set()
        for xi, feat in enumerate(feats):
            present = [m for m in models if len(d[(d["model"] == m) & (d["features"] == feat)])]
            for k, model in enumerate(present):
                vals = d[(d["model"] == model) & (d["features"] == feat)]["test_rmse"].to_numpy()
                x = xi + (k - (len(present) - 1) / 2) * width   # centre the bars of each group
                sd = vals.std(ddof=1) if len(vals) > 1 else 0.0
                ax.bar(x, vals.mean(), width=width * 0.92, yerr=sd, color=COLORS[model], alpha=0.9, capsize=3,
                       label=None if model in legend_done else model, zorder=2)
                legend_done.add(model)
                ax.scatter(x + rng.uniform(-0.05, 0.05, len(vals)), vals, s=10, color="black", alpha=0.45, zorder=3)
        ax.set_xticks(range(len(feats)), [FEATURE_LABELS[f] for f in feats])
        ax.set(title=f"{split.capitalize()} split", ylabel="Test RMSE (log S units)")
        ax.legend(frameon=False, ncol=3, loc="upper right")
    top = 1.18 * max(df.groupby(["split", "model", "features"])["test_rmse"].agg(lambda v: v.mean() + (v.std(ddof=1) if len(v) > 1 else 0)).max(),
                     df["test_rmse"].max())
    axes[0][0].set_ylim(0, top)
    fig.tight_layout()
    fig.savefig(_fig_dir(cfg) / "fig4_model_comparison.png")
    plt.close(fig)


def fig_worst_molecules(cfg: dict, n: int = 8) -> None:
    """Structure drawings of the molecules with the largest MLP errors (seed 0, random split)."""
    from rdkit import Chem
    from rdkit.Chem import Draw

    path = resolve(cfg["output_dir"]) / "worst_predictions_mlp.csv"
    if not path.exists():
        return
    w = pd.read_csv(path).head(n)
    cols = 4
    rows = int(np.ceil(len(w) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.1 * cols, 2.7 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (_, r) in zip(axes.ravel(), w.iterrows()):
        ax.imshow(Draw.MolToImage(Chem.MolFromSmiles(r["smiles"]), size=(420, 300)))
        ax.set_title(f"{str(r['id'])[:32]}\nmeasured {r['y_true']:.2f}, predicted {r['y_pred']:.2f}", fontsize=9, fontweight="normal")
    fig.tight_layout()
    fig.savefig(_fig_dir(cfg) / "fig5_worst_predictions.png")
    plt.close(fig)


def make_all_figures(cfg: dict) -> None:
    """Create every figure whose inputs exist."""
    for fn in (fig_data_overview, fig_learning_curves, fig_pred_vs_actual, fig_model_comparison):
        fn(cfg)
        log.info("created %s", fn.__name__)
    # The worst-molecule drawing needs the error analysis, which is produced by `figures` afterwards.
    fig_worst_molecules(cfg)
