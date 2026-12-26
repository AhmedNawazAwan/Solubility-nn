"""End-to-end smoke test of the experiment runner on a tiny synthetic dataset (a few seconds)."""
import copy
import json

import numpy as np
import pandas as pd
import pytest

from solubility.analysis import load_results, summarize
from solubility.config import load_config
from solubility.experiments import Context, plan, run_one, run_stage


def _tiny_dataset(path):
    # A few acyclic molecules plus many distinct ring systems, so that a scaffold split is feasible.
    rings = ["C1CC1", "C1CCC1", "C1CCCC1", "C1CCCCC1", "c1ccccc1", "c1ccncc1", "c1ccoc1", "c1ccsc1",
             "C1CCOC1", "C1CCNC1", "c1ccc2ccccc2c1", "c1cnccn1", "c1cncnc1", "C1COCCO1", "C1CCSC1",
             "C1CCCCCC1", "c1ccc2[nH]ccc2c1", "c1cc[nH]c1"]
    smiles = (
        [("C" * n) + "O" for n in range(1, 7)]
        + [("C" * n) + "N" for n in range(1, 7)]
        + [r + sub for r in rings for sub in ("C", "CC", "CO")]
    )
    rng = np.random.RandomState(0)
    y = [-0.3 * len(s) + rng.normal(0, 0.2) for s in smiles]
    pd.DataFrame({"Compound ID": [f"m{i}" for i in range(len(smiles))], "smiles": smiles,
                  "measured log solubility in mols per litre": y}).to_csv(path, index=False)


@pytest.fixture()
def tiny_cfg(tmp_path):
    raw = tmp_path / "raw.csv"
    _tiny_dataset(raw)
    cfg = copy.deepcopy(load_config())
    cfg["data"].update(raw_csv=str(raw), clean_csv=str(tmp_path / "clean.csv"), report_json=str(tmp_path / "rep.json"))
    cfg["output_dir"] = str(tmp_path / "out")
    cfg["features"]["ecfp_bits"] = 128
    cfg["seeds"] = [0, 1]
    cfg["training"].update(max_epochs=8, patience=4)
    cfg["mlp_grid"] = {"hidden": [[16]], "lr": [0.003], "dropout": [0.0], "weight_decay": [0.0]}
    cfg["gnn_grid"] = {"hidden": [16], "layers": [2], "lr": [0.003], "dropout": [0.0], "weight_decay": [0.0]}
    cfg["rf_grid"] = {"n_estimators": [10], "max_features": ["sqrt"], "min_samples_leaf": [1]}
    return cfg


@pytest.mark.parametrize("split", ["random", "scaffold"])
@pytest.mark.parametrize("model,feat", [("RF", "ecfp"), ("MLP", "desc"), ("MLP", "ecfp+desc"), ("GNN", "graph")])
def test_run_one_returns_finite_metrics(tiny_cfg, split, model, feat):
    ctx = Context(tiny_cfg)
    rec = run_one(ctx, split, 0, feat, model)
    assert rec["n_train"] + rec["n_val"] + rec["n_test"] == len(ctx.y)
    for subset in ("train", "val", "test"):
        assert all(np.isfinite(v) for v in rec["metrics"][subset].values())
    json.dumps(rec)  # must be serialisable


def test_plan_sizes(tiny_cfg):
    assert len(plan("core", tiny_cfg)) == 2
    assert len(plan("gnn", tiny_cfg)) == 2 * len(tiny_cfg["seeds"])
    assert len(plan("all", tiny_cfg)) == len(set(plan("all", tiny_cfg)))


def test_run_stage_is_resumable_and_summarisable(tiny_cfg):
    run_stage(tiny_cfg, "core")
    first = load_results(tiny_cfg)
    run_stage(tiny_cfg, "core")  # second call must not duplicate finished settings
    assert len(load_results(tiny_cfg)) == len(first) == 2
    tables = summarize(tiny_cfg)
    assert {"summary", "core", "paired", "all"} <= set(tables)
