"""Aggregation of raw results into tables, plus the prediction error analysis."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .config import resolve
from .data import load_clean
from .features import descriptor_matrix, ecfp_matrix
from .splits import murcko_scaffold
from .utils import read_jsonl, write_json

METRICS = ("mae", "rmse", "r2")
FEATURE_ORDER = {"ecfp": 0, "desc": 1, "ecfp+desc": 2, "graph": 3}
MODEL_ORDER = {"RF": 0, "MLP": 1, "GNN": 2}


def load_results(cfg: dict) -> pd.DataFrame:
    """Flatten every raw JSONL record into one row (columns such as ``test_rmse``, ``train_mae``)."""
    raw_dir = resolve(cfg["output_dir"]) / "raw"
    rows = []
    for path in sorted(raw_dir.glob("*.jsonl")):
        for r in read_jsonl(path):
            row = {k: r[k] for k in ("split", "seed", "features", "model", "n_train", "n_val", "n_test", "seconds")}
            row["hyperparameters"] = json.dumps(r["hyperparameters"])
            for key in ("n_params", "best_epoch", "epochs_run"):
                row[key] = r.get(key)
            for subset in ("train", "val", "test"):
                for m in METRICS:
                    row[f"{subset}_{m}"] = r["metrics"][subset][m]
            rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # Two processes may (rarely) finish the same setting; the runs are deterministic, keep the first.
    df = df.drop_duplicates(["split", "seed", "features", "model"], keep="first")
    df["_o"] = df["model"].map(MODEL_ORDER) * 10 + df["features"].map(FEATURE_ORDER)
    return df.sort_values(["split", "seed", "_o"]).drop(columns="_o").reset_index(drop=True)


def summarize(cfg: dict) -> dict[str, pd.DataFrame]:
    """Write ``summary_seeds.csv``, ``core_seed0.csv`` and ``paired_differences.csv``."""
    out = resolve(cfg["output_dir"])
    df = load_results(cfg)
    if df.empty:
        raise SystemExit("No raw results found - run `python -m solubility run` first.")
    df.to_csv(out / "all_runs.csv", index=False)

    # Mean +/- standard deviation over seeds (sample std, ddof=1).
    agg = {f"test_{m}": ["mean", "std"] for m in METRICS}
    agg.update({f"train_{m}": ["mean"] for m in ("rmse",)})
    summary = df.groupby(["split", "model", "features"]).agg({**agg, "seed": "count"})
    summary.columns = ["_".join(c) if c[1] else c[0] for c in summary.columns]
    summary = summary.rename(columns={"seed_count": "n_seeds"}).reset_index()
    summary["_o"] = summary["model"].map(MODEL_ORDER) * 10 + summary["features"].map(FEATURE_ORDER)
    summary = summary.sort_values(["split", "features", "_o"], key=lambda s: s.map(FEATURE_ORDER) if s.name == "features" else s)
    summary = summary.drop(columns="_o")
    summary.to_csv(out / "summary_seeds.csv", index=False)

    core = df[(df["seed"] == 0) & (df["features"] == "ecfp") | ((df["seed"] == 0) & (df["model"] == "GNN"))]
    core.to_csv(out / "core_seed0.csv", index=False)

    paired = _paired_differences(df)
    paired.to_csv(out / "paired_differences.csv", index=False)
    return {"summary": summary, "core": core, "paired": paired, "all": df}


def _paired_differences(df: pd.DataFrame) -> pd.DataFrame:
    """Per-seed differences in test RMSE between two models evaluated on *identical* splits."""
    pairs = [
        ("MLP", "ecfp", "RF", "ecfp"),
        ("MLP", "desc", "RF", "desc"),
        ("MLP", "ecfp+desc", "RF", "ecfp+desc"),
        ("GNN", "graph", "MLP", "ecfp"),
        ("GNN", "graph", "RF", "ecfp"),
        ("GNN", "graph", "RF", "desc"),
        ("GNN", "graph", "MLP", "desc"),
        ("GNN", "graph", "RF", "ecfp+desc"),
        ("GNN", "graph", "MLP", "ecfp+desc"),
        ("MLP", "desc", "MLP", "ecfp"),
        ("MLP", "ecfp+desc", "MLP", "ecfp"),
        ("RF", "desc", "RF", "ecfp"),
        ("RF", "ecfp+desc", "RF", "ecfp"),
    ]
    rows = []
    for split in sorted(df["split"].unique()):
        d = df[df["split"] == split]
        for m1, f1, m2, f2 in pairs:
            a = d[(d["model"] == m1) & (d["features"] == f1)].set_index("seed")["test_rmse"]
            b = d[(d["model"] == m2) & (d["features"] == f2)].set_index("seed")["test_rmse"]
            common = a.index.intersection(b.index)
            if len(common) == 0:
                continue
            diff = a.loc[common] - b.loc[common]
            rows.append(
                {
                    "split": split,
                    "comparison": f"{m1}[{f1}] - {m2}[{f2}]",
                    "n_seeds": len(common),
                    "mean_rmse_diff": diff.mean(),
                    "std_rmse_diff": diff.std(ddof=1) if len(common) > 1 else np.nan,
                    "first_model_better_in": int((diff < 0).sum()),
                }
            )
    return pd.DataFrame(rows)


def export_report_data(cfg: dict) -> dict:
    """Collect every number used in the final report into ``results/report_data.json``."""
    out = resolve(cfg["output_dir"])
    df = load_results(cfg)

    def records(frame: pd.DataFrame) -> list[dict]:
        return json.loads(frame.to_json(orient="records"))  # NaN -> null

    def load(name: str):
        path = out / name
        return json.loads(path.read_text()) if path.exists() else None

    summary = pd.read_csv(out / "summary_seeds.csv")
    paired = pd.read_csv(out / "paired_differences.csv")
    keep = ["split", "model", "features", "seed", "n_train", "n_val", "n_test", "seconds", "n_params",
            "best_epoch", "epochs_run", "hyperparameters"] + [f"{s}_{m}" for s in ("train", "val", "test") for m in METRICS]
    clean = load_clean(cfg)
    logp = descriptor_matrix(clean["smiles"].tolist())[:, 1]
    data = {
        "logp_target_pearson_r": float(np.corrcoef(logp, clean["y"].to_numpy())[0, 1]),
        "n_acyclic_molecules": int(sum(murcko_scaffold(s) == "" for s in clean["smiles"])),
        "data_report": load("data_report.json"),
        "summary": records(summary),
        "paired": records(paired),
        "runs": records(df[keep]),
        "backprop": load("backprop_check.json"),
        "overfit_check": load("overfit_check.json"),
        "error_analysis": load("error_analysis.json"),
        "config": cfg,
    }
    write_json(data, out / "report_data.json")
    return data


# ---------------------------------------------------------------- error analysis
BINS = [(-np.inf, -6.0, "log S < -6 (very insoluble)"), (-6.0, -4.0, "-6 to -4"), (-4.0, -2.0, "-4 to -2"),
        (-2.0, np.inf, "log S >= -2 (soluble)")]


def error_analysis(cfg: dict, split: str = "random", features: str = "ecfp") -> dict:
    """Where does the MLP fail? Worst predictions and error versus measured solubility (seed 0)."""
    out = resolve(cfg["output_dir"])
    pred_dir = out / "predictions"
    clean = load_clean(cfg).set_index("smiles")
    result: dict = {"split": split, "seed": 0, "features": features}

    tables = {}
    for model, feat in (("RF", features), ("MLP", features), ("GNN", "graph")):
        path = pred_dir / f"{split}_seed0_{model}_{feat}.csv"
        if path.exists():
            tables[model] = pd.read_csv(path)
    if "MLP" not in tables:
        return result

    mlp = tables["MLP"].copy()
    mlp["abs_error"] = (mlp["y_pred"] - mlp["y_true"]).abs()
    mlp["error"] = mlp["y_pred"] - mlp["y_true"]
    mlp["heavy_atoms"] = descriptor_matrix(mlp["smiles"].tolist())[:, 8]
    worst = mlp.sort_values("abs_error", ascending=False).head(10)
    worst.to_csv(out / "worst_predictions_mlp.csv", index=False)
    result["worst_10_mlp"] = worst[["id", "smiles", "y_true", "y_pred", "error"]].round(3).to_dict("records")

    # Error by measured-solubility range, for every model with seed-0 predictions.
    by_range = []
    for model, t in tables.items():
        ae = (t["y_pred"] - t["y_true"]).abs()
        for lo, hi, label in BINS:
            mask = (t["y_true"] >= lo) & (t["y_true"] < hi)
            if mask.sum():
                by_range.append({"model": model, "range": label, "n": int(mask.sum()),
                                 "mae": float(ae[mask].mean()), "mean_signed_error": float((t["y_pred"] - t["y_true"])[mask].mean())})
    result["error_by_solubility_range"] = by_range

    # Are the largest errors concentrated in particular kinds of molecules?
    k = max(1, int(round(0.1 * len(mlp))))
    top = mlp.nlargest(k, "abs_error")
    result["top_decile"] = {
        "n": int(k),
        "mean_heavy_atoms_top": float(top["heavy_atoms"].mean()),
        "mean_heavy_atoms_all": float(mlp["heavy_atoms"].mean()),
        "share_with_y_below_minus6_top": float((top["y_true"] < -6).mean()),
        "share_with_y_below_minus6_all": float((mlp["y_true"] < -6).mean()),
        "share_of_total_squared_error": float((top["error"] ** 2).sum() / (mlp["error"] ** 2).sum()),
        "ids_with_merged_duplicates": [
            str(i) for i in top["id"] if int(clean.loc[clean["id"] == i, "n_merged"].iloc[0]) > 1
        ] if (clean["id"].isin(top["id"])).any() else [],
    }
    # Fingerprint collisions: distinct molecules that receive an *identical* ECFP bit vector (for example
    # long linear alkanols) can never be told apart by a fingerprint model, whatever its capacity.
    f = cfg["features"]
    fp = ecfp_matrix(clean.reset_index()["smiles"].tolist(), f["ecfp_radius"], f["ecfp_bits"])
    groups: dict[bytes, list[int]] = {}
    for i, row in enumerate(fp):
        groups.setdefault(row.tobytes(), []).append(i)
    colliding = [g for g in groups.values() if len(g) > 1]
    y_all = clean["y"].to_numpy()
    spreads = [float(y_all[g].max() - y_all[g].min()) for g in colliding]
    largest = max(colliding, key=lambda g: y_all[g].max() - y_all[g].min()) if colliding else []
    ids = clean["id"].to_numpy()
    result["fingerprint_collisions"] = {
        "n_molecules": int(len(fp)),
        "n_distinct_fingerprints": int(len(groups)),
        "n_groups_with_collisions": int(len(colliding)),
        "n_molecules_in_collisions": int(sum(len(g) for g in colliding)),
        "mean_target_spread_in_group": float(np.mean(spreads)) if spreads else 0.0,
        "max_target_spread_in_group": float(np.max(spreads)) if spreads else 0.0,
        "largest_spread_group": [[str(ids[i]), float(y_all[i])] for i in largest],
    }

    # Acyclic molecules never reach the scaffold-split test sets (they share the empty scaffold and are
    # always assigned to training). How hard are ring-containing molecules in the *random* split?
    rows = []
    for model, t in tables.items():
        ring = np.array([murcko_scaffold(s) != "" for s in t["smiles"]])
        err = t["y_pred"].to_numpy() - t["y_true"].to_numpy()
        rows.append({"model": model, "n_acyclic": int((~ring).sum()), "n_ring": int(ring.sum()),
                     "rmse_acyclic": float(np.sqrt(np.mean(err[~ring] ** 2))),
                     "rmse_ring": float(np.sqrt(np.mean(err[ring] ** 2))),
                     "rmse_all": float(np.sqrt(np.mean(err ** 2)))})
    result["acyclic_vs_ring_in_this_split"] = rows

    if "RF" in tables:
        both = mlp.merge(tables["RF"], on=["id", "smiles", "y_true"], suffixes=("_mlp", "_rf"))
        both["ae_mlp"] = (both["y_pred_mlp"] - both["y_true"]).abs()
        both["ae_rf"] = (both["y_pred_rf"] - both["y_true"]).abs()
        result["mlp_vs_rf"] = {
            "n_test": int(len(both)),
            "mlp_better_on": int((both["ae_mlp"] < both["ae_rf"]).sum()),
            "correlation_of_abs_errors": float(np.corrcoef(both["ae_mlp"], both["ae_rf"])[0, 1]),
        }
    write_json(result, out / "error_analysis.json")
    return result
