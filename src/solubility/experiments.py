"""Experiment orchestration.

Protocol (identical for every model so that differences can be attributed to the model/representation):

1. build a train / validation / test split (random or scaffold) for a given seed;
2. compute features; descriptors are standardised with *training-set* statistics only;
3. standardise the target with *training-set* mean/std (neural networks only);
4. run a small hyper-parameter grid, training on the training set and scoring on the **validation**
   set; the configuration with the lowest validation error is selected;
5. evaluate the selected model on the held-out **test** set exactly once and log the result.

Every finished setting is appended to ``results/raw/<model>.jsonl``; interrupted runs resume where
they stopped. Seed-0 predictions and learning curves are saved for plots and error analysis.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .baselines import tune_random_forest
from .config import resolve
from .data import load_clean
from .features import FeatureStore
from .gnn import MPNN, GraphBatches, mol_to_graph
from .metrics import regression_report
from .models import MLP, count_parameters
from .splits import make_split
from .training import TabularBatches, predict, train_model
from .utils import append_jsonl, ensure_dir, iter_grid, read_jsonl, set_seed, write_json

log = logging.getLogger("solubility")

SPLITS = ("random", "scaffold")


# --------------------------------------------------------------------------- planning
def plan(stage: str, cfg: dict) -> list[tuple[str, int, str, str]]:
    """Return the list of ``(split, seed, features, model)`` settings belonging to a stage.

    * ``core``     - essential experiment: random split, seed 0, ECFP, RF baseline + MLP
    * ``scaffold`` - Extension A: the same on a scaffold split
    * ``seeds``    - Extension B: ECFP experiments repeated over all seeds on both splits
    * ``features`` - Extension B: descriptor and ECFP+descriptor representations
    * ``gnn``      - Extension C: message-passing network on molecular graphs
    * ``all``      - everything above
    """
    seeds = cfg["seeds"]
    classic = ("RF", "MLP")
    if stage == "core":
        return [("random", 0, "ecfp", m) for m in classic]
    if stage == "scaffold":
        return [("scaffold", 0, "ecfp", m) for m in classic]
    if stage == "seeds":
        return [(s, seed, "ecfp", m) for s in SPLITS for seed in seeds for m in classic]
    if stage == "features":
        return [(s, seed, f, m) for s in SPLITS for seed in seeds for f in ("desc", "ecfp+desc") for m in classic]
    if stage == "gnn":
        return [(s, seed, "graph", "GNN") for s in SPLITS for seed in seeds]
    if stage == "all":
        out: list = []
        for sub in ("core", "scaffold", "seeds", "features", "gnn"):
            out += [item for item in plan(sub, cfg) if item not in out]
        return out
    raise ValueError(f"Unknown stage {stage!r}")


# --------------------------------------------------------------------------- shared context
class Context:
    """Holds the cleaned dataset and the (lazily built) feature and graph caches."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.df = load_clean(cfg)
        self.smiles: list[str] = self.df["smiles"].tolist()
        self.y = self.df["y"].to_numpy(dtype=float)
        f = cfg["features"]
        self.store = FeatureStore(self.smiles, f["ecfp_radius"], f["ecfp_bits"])
        self._graphs = None

    @property
    def graphs(self):
        if self._graphs is None:
            self._graphs = [mol_to_graph(s) for s in self.smiles]
        return self._graphs


# --------------------------------------------------------------------------- one setting
def _train_kwargs(cfg: dict) -> dict:
    t = cfg["training"]
    return dict(
        max_epochs=t["max_epochs"], patience=t["patience"], loss=t["loss"], clip_grad_norm=t["clip_grad_norm"]
    )


def _fit_network(make_model, grid, train_data, val_data, seed, cfg):
    """Train one network per grid point; keep the one with the lowest validation loss."""
    best_hp, best = None, None
    for hp in iter_grid(grid):
        set_seed(seed)  # same random initialisation recipe for every candidate
        result = train_model(
            make_model(hp), train_data, val_data,
            lr=hp["lr"], weight_decay=hp["weight_decay"], seed=seed, **_train_kwargs(cfg),
        )
        if best is None or result.best_val_loss < best.best_val_loss:
            best_hp, best = hp, result
    return best_hp, best


def run_one(ctx: Context, split_kind: str, seed: int, feat: str, model_name: str) -> dict:
    """Run a single (split, seed, features, model) experiment and return its result record."""
    cfg = ctx.cfg
    split = make_split(split_kind, ctx.smiles, seed, tuple(cfg["split"]["fractions"]))
    tr, va, te = split.train, split.val, split.test
    y_tr, y_va, y_te = ctx.y[tr], ctx.y[va], ctx.y[te]
    start = time.perf_counter()
    extra: dict = {}

    if model_name == "RF":
        X = ctx.store.get(feat, tr)
        model, hp = tune_random_forest(
            X[tr], y_tr, X[va], y_va, cfg["rf_grid"], seed, n_jobs=cfg["num_threads"]
        )
        pred = {"train": model.predict(X[tr]), "val": model.predict(X[va]), "test": model.predict(X[te])}
    else:
        # Neural networks: standardise targets with training statistics only.
        mu, sd = y_tr.mean(), y_tr.std()
        bs = cfg["training"]["batch_size"]
        if model_name == "MLP":
            X = ctx.store.get(feat, tr)
            make_data = lambda idx, y: TabularBatches(X[idx], (y - mu) / sd, bs, seed)
            make_model = lambda hp: MLP(X.shape[1], tuple(hp["hidden"]), hp["dropout"])
            grid = cfg["mlp_grid"]
        elif model_name == "GNN":
            graphs = ctx.graphs
            make_data = lambda idx, y: GraphBatches([graphs[i] for i in idx], (y - mu) / sd, bs, seed)
            make_model = lambda hp: MPNN(hp["hidden"], hp["layers"], hp["dropout"])
            grid = cfg["gnn_grid"]
        else:
            raise ValueError(f"Unknown model {model_name!r}")

        train_data, val_data = make_data(tr, y_tr), make_data(va, y_va)
        hp, result = _fit_network(make_model, grid, train_data, val_data, seed, cfg)
        model = result.model
        test_data = make_data(te, y_te)  # created only after model selection is finished
        back = lambda p: p * sd + mu
        pred = {
            "train": back(predict(model, train_data.eval())),
            "val": back(predict(model, val_data.eval())),
            "test": back(predict(model, test_data.eval())),
        }
        extra = {
            "n_params": count_parameters(model),
            "best_epoch": result.best_epoch,
            "epochs_run": result.epochs_run,
        }
        if seed == 0:
            write_json(
                {**result.history, "best_epoch": result.best_epoch, "units": "MSE of standardised log S"},
                resolve(cfg["output_dir"]) / "histories" / f"{split_kind}_seed{seed}_{model_name}_{feat}.json",
            )

    metrics = {
        "train": regression_report(y_tr, pred["train"]),
        "val": regression_report(y_va, pred["val"]),
        "test": regression_report(y_te, pred["test"]),  # the only use of the test labels
    }
    if seed == 0:
        out = ensure_dir(resolve(cfg["output_dir"]) / "predictions")
        pd.DataFrame(
            {"id": ctx.df["id"].iloc[te].to_numpy(), "smiles": [ctx.smiles[i] for i in te],
             "y_true": y_te, "y_pred": pred["test"]}
        ).to_csv(out / f"{split_kind}_seed{seed}_{model_name}_{feat}.csv", index=False)

    return {
        "split": split_kind, "seed": seed, "features": feat, "model": model_name,
        "n_train": len(tr), "n_val": len(va), "n_test": len(te),
        "hyperparameters": hp, "metrics": metrics,
        "seconds": round(time.perf_counter() - start, 1), **extra,
    }


# --------------------------------------------------------------------------- stages
def run_stage(cfg: dict, stage: str, models: list[str] | None = None, reverse: bool = False) -> None:
    """Run all not-yet-finished settings of a stage, appending results to ``results/raw``.

    Finished settings are re-read from disk before every run, so several processes can share one
    plan: start a second process with ``reverse=True`` to work through the plan from the other end.
    """
    torch.set_num_threads(cfg["num_threads"])
    ctx = Context(cfg)
    raw_dir = ensure_dir(resolve(cfg["output_dir"]) / "raw")
    todo = [p for p in plan(stage, cfg) if models is None or p[3] in models]
    if reverse:
        todo = todo[::-1]
    for n, (split, seed, feat, model) in enumerate(todo, 1):
        path = raw_dir / f"{model.lower()}.jsonl"
        if (split, seed, feat) in {(r["split"], r["seed"], r["features"]) for r in read_jsonl(path)}:
            continue
        record = run_one(ctx, split, seed, feat, model)
        append_jsonl(record, path)
        m = record["metrics"]["test"]
        log.info(
            "[%d/%d] %-8s %-9s %-9s seed=%d | test RMSE %.3f MAE %.3f R2 %.3f | %.0fs",
            n, len(todo), split, model, feat, seed, m["rmse"], m["mae"], m["r2"], record["seconds"],
        )


def overfit_check(cfg: dict) -> dict:
    """Sanity check: an MLP must be able to (almost) memorise a tiny training subset."""
    ctx = Context(cfg)
    rng = np.random.RandomState(0)
    idx = rng.choice(len(ctx.y), 32, replace=False)
    X, y = ctx.store.ecfp[idx], ctx.y[idx]
    mu, sd = y.mean(), y.std()
    data = TabularBatches(X, (y - mu) / sd, batch_size=8, seed=0)
    set_seed(0)
    model = MLP(X.shape[1], (256, 128))
    res = train_model(model, data, data, lr=1e-3, max_epochs=150, patience=150, seed=0)
    out = {
        "n_molecules": 32,
        "initial_train_loss": res.history["train_loss"][0],
        "final_train_loss": res.history["train_loss"][-1],
        "train_rmse_logS_after_training": float(np.sqrt(np.mean((predict(model, data.eval()) * sd + mu - y) ** 2))),
        "epochs": res.epochs_run,
    }
    write_json(out, resolve(cfg["output_dir"]) / "overfit_check.json")
    return out
