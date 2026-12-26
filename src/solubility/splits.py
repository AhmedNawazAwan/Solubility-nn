"""Train / validation / test splitting: random and Bemis-Murcko scaffold splits."""
from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from rdkit.Chem.Scaffolds import MurckoScaffold

from .features import mol_from_smiles


@dataclass
class Split:
    """Index arrays into the cleaned dataset."""

    train: np.ndarray
    val: np.ndarray
    test: np.ndarray

    def sizes(self) -> tuple[int, int, int]:
        return len(self.train), len(self.val), len(self.test)


def _sizes(n: int, fractions: tuple[float, float, float]) -> tuple[int, int, int]:
    n_train = int(round(fractions[0] * n))
    n_val = int(round(fractions[1] * n))
    return n_train, n_val, n - n_train - n_val


def random_split(n: int, seed: int, fractions=(0.8, 0.1, 0.1)) -> Split:
    """Uniformly random split of ``n`` molecules (reproducible through ``seed``)."""
    perm = np.random.RandomState(seed).permutation(n)
    n_train, n_val, _ = _sizes(n, fractions)
    return Split(np.sort(perm[:n_train]), np.sort(perm[n_train : n_train + n_val]), np.sort(perm[n_train + n_val :]))


def murcko_scaffold(smiles: str) -> str:
    """Bemis-Murcko scaffold SMILES (empty string for acyclic molecules)."""
    return MurckoScaffold.MurckoScaffoldSmiles(mol=mol_from_smiles(smiles), includeChirality=False)


def scaffold_split(smiles: list[str], seed: int, fractions=(0.8, 0.1, 0.1)) -> Split:
    """Group molecules by Bemis-Murcko scaffold so no scaffold appears in more than one subset.

    This is the "balanced" scaffold split used by Chemprop: scaffold groups larger than half of the
    validation/test size are placed in the training set first (they could never be balanced
    otherwise); the remaining groups are shuffled with ``seed`` and filled into train, then
    validation, then test. Different seeds therefore give different (but always scaffold-disjoint)
    splits. All acyclic molecules share the empty scaffold and are therefore kept together; because
    that group is large it always ends up in the training set.
    """
    n = len(smiles)
    n_train, n_val, n_test = _sizes(n, fractions)

    groups: dict[str, list[int]] = defaultdict(list)
    for i, smi in enumerate(smiles):
        groups[murcko_scaffold(smi)].append(i)
    index_sets = list(groups.values())

    big = [s for s in index_sets if len(s) > n_val / 2 or len(s) > n_test / 2]
    small = [s for s in index_sets if not (len(s) > n_val / 2 or len(s) > n_test / 2)]
    rng = random.Random(seed)
    rng.shuffle(big)
    rng.shuffle(small)

    train: list[int] = []
    val: list[int] = []
    test: list[int] = []
    for group in big + small:
        if len(train) + len(group) <= n_train:
            train += group
        elif len(val) + len(group) <= n_val:
            val += group
        else:
            test += group
    if not train or not val or not test:
        raise ValueError(
            f"Scaffold split produced an empty subset (sizes {len(train)}/{len(val)}/{len(test)}); "
            "the dataset has too few distinct scaffolds for these split fractions."
        )
    return Split(*(np.sort(np.asarray(s, dtype=int)) for s in (train, val, test)))


def make_split(kind: str, smiles: list[str], seed: int, fractions=(0.8, 0.1, 0.1)) -> Split:
    """Dispatch on the split protocol name (``"random"`` or ``"scaffold"``)."""
    if kind == "random":
        return random_split(len(smiles), seed, fractions)
    if kind == "scaffold":
        return scaffold_split(smiles, seed, fractions)
    raise ValueError(f"Unknown split kind {kind!r}")
