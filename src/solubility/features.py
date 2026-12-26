"""Molecular featurisation for the MLP and the random-forest baseline.

Three fixed-length representations are available:

* ``ecfp``      - Extended-Connectivity Fingerprint (Morgan, radius 2, 2048 bits): the primary
                  representation of the core study, never tuned;
* ``desc``      - twelve RDKit physicochemical descriptors (Extension B);
* ``ecfp+desc`` - the concatenation of both (Extension B).

Descriptors are standardised with statistics computed on the **training rows only**, then applied to
the validation and test rows (no information leaks from held-out molecules).
"""
from __future__ import annotations

import numpy as np
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdFingerprintGenerator, rdMolDescriptors

FEATURE_KINDS = ("ecfp", "desc", "ecfp+desc")

DESCRIPTOR_NAMES = [
    "MolWt",
    "MolLogP",
    "TPSA",
    "NumHDonors",
    "NumHAcceptors",
    "NumRotatableBonds",
    "RingCount",
    "NumAromaticRings",
    "HeavyAtomCount",
    "FractionCSP3",
    "NumHeteroatoms",
    "AromaticProportion",
]


def mol_from_smiles(smiles: str) -> Chem.Mol:
    """Parse a SMILES string, raising ``ValueError`` for invalid structures."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    return mol


def ecfp_matrix(smiles: list[str], radius: int = 2, n_bits: int = 2048) -> np.ndarray:
    """Binary Morgan fingerprints, shape ``(n_molecules, n_bits)``, dtype float32."""
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    out = np.zeros((len(smiles), n_bits), dtype=np.float32)
    for i, smi in enumerate(smiles):
        out[i] = gen.GetFingerprintAsNumPy(mol_from_smiles(smi))
    return out


def descriptor_vector(mol: Chem.Mol) -> list[float]:
    """The twelve physicochemical descriptors for one molecule (order = ``DESCRIPTOR_NAMES``)."""
    n_heavy = mol.GetNumHeavyAtoms()
    n_arom = sum(a.GetIsAromatic() for a in mol.GetAtoms())
    return [
        Descriptors.MolWt(mol),
        Crippen.MolLogP(mol),
        rdMolDescriptors.CalcTPSA(mol),
        Lipinski.NumHDonors(mol),
        Lipinski.NumHAcceptors(mol),
        Lipinski.NumRotatableBonds(mol),
        rdMolDescriptors.CalcNumRings(mol),
        rdMolDescriptors.CalcNumAromaticRings(mol),
        n_heavy,
        rdMolDescriptors.CalcFractionCSP3(mol),
        rdMolDescriptors.CalcNumHeteroatoms(mol),
        n_arom / max(n_heavy, 1),
    ]


def descriptor_matrix(smiles: list[str]) -> np.ndarray:
    """Raw (unscaled) descriptors, shape ``(n_molecules, 12)``, dtype float32."""
    return np.asarray([descriptor_vector(mol_from_smiles(s)) for s in smiles], dtype=np.float32)


class FeatureStore:
    """Computes raw features once and serves split-specific, leakage-free feature matrices."""

    def __init__(self, smiles: list[str], radius: int = 2, n_bits: int = 2048):
        self.smiles = list(smiles)
        self.ecfp = ecfp_matrix(self.smiles, radius, n_bits)
        self.desc = descriptor_matrix(self.smiles)

    def get(self, kind: str, train_idx: np.ndarray) -> np.ndarray:
        """Return the feature matrix for **all** molecules, scaled using ``train_idx`` statistics only."""
        if kind not in FEATURE_KINDS:
            raise ValueError(f"Unknown feature kind {kind!r}; choose from {FEATURE_KINDS}")
        if kind == "ecfp":
            return self.ecfp
        mean = self.desc[train_idx].mean(axis=0)
        std = self.desc[train_idx].std(axis=0)
        std[std < 1e-8] = 1.0  # guard against constant descriptors
        scaled = (self.desc - mean) / std
        if kind == "desc":
            return scaled.astype(np.float32)
        return np.concatenate([self.ecfp, scaled], axis=1).astype(np.float32)
