"""Loading and cleaning the Delaney (ESOL) aqueous-solubility dataset.

Cleaning steps (all counted and written to ``results/data_report.json``):

1. every SMILES string is parsed with RDKit; unparsable molecules are logged and removed;
2. molecules are canonicalised; rows that map to the *same* canonical SMILES are merged into one
   record whose target is the mean of the merged measurements. Identical model inputs with different
   labels would otherwise be able to fall on opposite sides of a train/test split;
3. the target distribution is summarised (outliers are reported, never silently removed).
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

from .config import resolve
from .utils import write_json

RDLogger.DisableLog("rdApp.*")  # we report invalid molecules ourselves
log = logging.getLogger("solubility")


def load_raw(cfg: dict) -> pd.DataFrame:
    """Read the raw CSV and return a frame with the columns ``id``, ``smiles`` and ``y``."""
    d = cfg["data"]
    raw = pd.read_csv(resolve(d["raw_csv"]))
    return pd.DataFrame(
        {
            "id": raw[d["id_col"]].astype(str),
            "smiles": raw[d["smiles_col"]].astype(str).str.strip(),
            "y": raw[d["target_col"]].astype(float),
        }
    )


def clean_molecules(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Validate and de-duplicate molecules. Returns the clean frame and a report dictionary."""
    n_raw = len(df)

    canonical: list[str | None] = []
    invalid_ids: list[str] = []
    for mol_id, smi in zip(df["id"], df["smiles"]):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            invalid_ids.append(mol_id)
            canonical.append(None)
            log.warning("Removing unparsable molecule %s: %r", mol_id, smi)
        else:
            canonical.append(Chem.MolToSmiles(mol))

    work = df.assign(canonical=canonical).dropna(subset=["canonical"]).reset_index(drop=True)
    n_valid = len(work)

    # Merge duplicates (same canonical SMILES); keep first occurrence order.
    grouped = work.groupby("canonical", sort=False)
    clean = grouped.agg(
        id=("id", "first"),
        y=("y", "mean"),
        n_merged=("y", "size"),
        y_spread=("y", lambda s: float(s.max() - s.min())),
        merged_ids=("id", lambda s: "|".join(s)),
    ).reset_index()
    clean = clean.rename(columns={"canonical": "smiles"})[
        ["id", "smiles", "y", "n_merged", "y_spread", "merged_ids"]
    ]
    dup = clean[clean["n_merged"] > 1]

    y = clean["y"].to_numpy()
    q1, q3 = np.percentile(y, [25, 75])
    iqr = q3 - q1
    report = {
        "n_raw": n_raw,
        "n_invalid_removed": len(invalid_ids),
        "invalid_ids": invalid_ids,
        "n_duplicate_groups": int(len(dup)),
        "n_duplicate_rows_merged": int(n_valid - len(clean)),
        "duplicate_max_target_spread": float(dup["y_spread"].max()) if len(dup) else 0.0,
        "duplicate_groups_detail": dup[["merged_ids", "y_spread"]].to_dict("records"),
        "n_final": int(len(clean)),
        "target": {
            "mean": float(y.mean()),
            "std": float(y.std(ddof=1)),
            "min": float(y.min()),
            "q1": float(q1),
            "median": float(np.median(y)),
            "q3": float(q3),
            "max": float(y.max()),
            "n_outliers_iqr_1_5": int(((y < q1 - 1.5 * iqr) | (y > q3 + 1.5 * iqr)).sum()),
        },
    }
    return clean, report


def prepare_dataset(cfg: dict, save: bool = True) -> pd.DataFrame:
    """Full data-preparation step: load, clean, report and (optionally) write the processed CSV."""
    raw = load_raw(cfg)
    clean, report = clean_molecules(raw)
    log.info(
        "ESOL: %d raw rows -> %d invalid removed, %d duplicate rows merged -> %d molecules",
        report["n_raw"],
        report["n_invalid_removed"],
        report["n_duplicate_rows_merged"],
        report["n_final"],
    )
    if save:
        out = resolve(cfg["data"]["clean_csv"])
        out.parent.mkdir(parents=True, exist_ok=True)
        clean.to_csv(out, index=False)
        write_json(report, resolve(cfg["data"]["report_json"]))
    return clean


def load_clean(cfg: dict) -> pd.DataFrame:
    """Return the cleaned dataset, running the preparation step first if it has not been run yet."""
    path = resolve(cfg["data"]["clean_csv"])
    if not path.exists():
        return prepare_dataset(cfg)
    return pd.read_csv(path)
