import numpy as np
import pytest

from solubility.features import DESCRIPTOR_NAMES, FeatureStore, ecfp_matrix, mol_from_smiles
from solubility.metrics import mae, r2, regression_report, rmse
from solubility.splits import murcko_scaffold, random_split, scaffold_split

SMILES = [
    "CCO", "CCCO", "CCCCO", "c1ccccc1", "Cc1ccccc1", "CCc1ccccc1", "c1ccc2ccccc2c1",
    "Cc1ccc2ccccc2c1", "C1CCCCC1", "CC1CCCCC1", "C1CCNCC1", "CC1CCNCC1", "CC(C)=O",
    "CCC(C)=O", "CCCCC", "CCCCCC", "OCC(O)CO", "c1ccncc1", "Cc1ccncc1", "CCCCCCC",
]


def test_ecfp_shape_binary_and_deterministic():
    a = ecfp_matrix(SMILES, 2, 1024)
    b = ecfp_matrix(SMILES, 2, 1024)
    assert a.shape == (len(SMILES), 1024)
    assert set(np.unique(a)) <= {0.0, 1.0}
    assert np.array_equal(a, b)


def test_invalid_smiles_raise():
    with pytest.raises(ValueError):
        mol_from_smiles("not valid(")


def test_descriptor_scaling_uses_training_rows_only():
    store = FeatureStore(SMILES, 2, 256)
    train = np.arange(10)
    X = store.get("desc", train)
    assert X.shape == (len(SMILES), len(DESCRIPTOR_NAMES))
    # Training rows have mean 0 / std 1 ...
    np.testing.assert_allclose(X[train].mean(axis=0), 0, atol=1e-5)
    # ... while the held-out rows generally do not (they were not used to fit the scaler).
    assert not np.allclose(X[10:].mean(axis=0), 0, atol=1e-3)


def test_concatenated_features_have_expected_width():
    store = FeatureStore(SMILES, 2, 256)
    assert store.get("ecfp+desc", np.arange(10)).shape[1] == 256 + len(DESCRIPTOR_NAMES)


def test_random_split_partitions_and_is_reproducible():
    s1, s2 = random_split(100, seed=3), random_split(100, seed=3)
    all_idx = np.concatenate([s1.train, s1.val, s1.test])
    assert sorted(all_idx) == list(range(100))
    assert s1.sizes() == (80, 10, 10)
    assert np.array_equal(s1.train, s2.train)
    assert not np.array_equal(s1.train, random_split(100, seed=4).train)


def test_scaffold_split_has_no_scaffold_overlap():
    split = scaffold_split(SMILES, seed=0, fractions=(0.6, 0.2, 0.2))
    scaf = lambda idx: {murcko_scaffold(SMILES[i]) for i in idx}
    assert not scaf(split.train) & scaf(split.val)
    assert not scaf(split.train) & scaf(split.test)
    assert not scaf(split.val) & scaf(split.test)
    all_idx = np.concatenate([split.train, split.val, split.test])
    assert sorted(all_idx) == list(range(len(SMILES)))


def test_metrics_match_scikit_learn():
    from sklearn import metrics as skm

    rng = np.random.RandomState(0)
    y, p = rng.normal(size=50), rng.normal(size=50)
    assert mae(y, p) == pytest.approx(skm.mean_absolute_error(y, p))
    assert rmse(y, p) == pytest.approx(skm.mean_squared_error(y, p) ** 0.5)
    assert r2(y, p) == pytest.approx(skm.r2_score(y, p))
    assert set(regression_report(y, p)) == {"mae", "rmse", "r2"}
