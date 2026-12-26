import pandas as pd

from solubility.data import clean_molecules


def _frame(rows):
    return pd.DataFrame(rows, columns=["id", "smiles", "y"])


def test_invalid_smiles_are_removed_and_counted():
    df = _frame([("a", "CCO", -0.2), ("bad", "not_a_smiles(", 1.0), ("c", "c1ccccc1", -1.6)])
    clean, report = clean_molecules(df)
    assert report["n_raw"] == 3
    assert report["n_invalid_removed"] == 1
    assert report["invalid_ids"] == ["bad"]
    assert len(clean) == 2


def test_duplicates_are_merged_by_canonical_smiles_with_mean_target():
    # "OCC" and "CCO" are the same molecule written differently.
    df = _frame([("a", "CCO", -1.0), ("b", "OCC", -2.0), ("c", "CC", -3.0)])
    clean, report = clean_molecules(df)
    assert len(clean) == 2
    assert report["n_duplicate_rows_merged"] == 1
    merged = clean.loc[clean["smiles"] == "CCO"].iloc[0]
    assert merged["y"] == -1.5
    assert merged["n_merged"] == 2
    assert report["duplicate_max_target_spread"] == 1.0


def test_clean_smiles_are_unique():
    df = _frame([("a", "CCO", -1.0), ("b", "OCC", -1.2), ("c", "CCC", -2.0)])
    clean, _ = clean_molecules(df)
    assert clean["smiles"].is_unique
