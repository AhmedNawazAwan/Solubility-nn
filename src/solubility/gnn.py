"""Graph neural network extension: molecular graphs and our own message-passing layers.

A molecule is a graph: **atoms are nodes** (element, degree, charge, hydrogens, hybridisation,
aromaticity, ring membership) and **bonds are edges** (bond type, conjugation, ring membership).
RDKit is used only to read the molecule; graph batching, message passing and read-out are
implemented here in plain PyTorch.

One message-passing layer, for every atom ``i`` with bonded neighbours ``j``::

    m_ij  = ReLU(W_m [h_j || e_ij])               message from neighbour j along bond e_ij
    agg_i = sum_j m_ij                            permutation-invariant aggregation
    h_i'  = LayerNorm(h_i + ReLU(W_u [h_i || agg_i]))     update with a residual connection

After ``L`` layers each atom state reflects its ``L``-hop chemical environment. The molecule vector is
the concatenation of sum- and mean-pooling over atoms, which is fed to an MLP head predicting log S.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from rdkit import Chem
from torch import nn

from .features import mol_from_smiles

ATOM_SYMBOLS = ["C", "N", "O", "S", "F", "Cl", "Br", "I", "P"]
DEGREES = [0, 1, 2, 3, 4, 5]
NUM_HS = [0, 1, 2, 3, 4]
HYBRIDISATIONS = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
]
BOND_TYPES = [
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
]


def _one_hot(value, choices) -> list[float]:
    """One-hot encoding with an extra final slot for "other"."""
    vec = [0.0] * (len(choices) + 1)
    vec[choices.index(value) if value in choices else len(choices)] = 1.0
    return vec


def atom_features(atom: Chem.Atom) -> list[float]:
    """Numerical description of one atom."""
    return (
        _one_hot(atom.GetSymbol(), ATOM_SYMBOLS)
        + _one_hot(atom.GetDegree(), DEGREES)
        + [float(atom.GetFormalCharge())]
        + _one_hot(atom.GetTotalNumHs(), NUM_HS)
        + _one_hot(atom.GetHybridization(), HYBRIDISATIONS)
        + [float(atom.GetIsAromatic()), float(atom.IsInRing())]
    )


def bond_features(bond: Chem.Bond) -> list[float]:
    """Numerical description of one bond."""
    return _one_hot(bond.GetBondType(), BOND_TYPES) + [float(bond.GetIsConjugated()), float(bond.IsInRing())]


ATOM_DIM = len(atom_features(Chem.MolFromSmiles("C").GetAtomWithIdx(0)))
BOND_DIM = len(bond_features(Chem.MolFromSmiles("CC").GetBondWithIdx(0)))


@dataclass
class Graph:
    """One molecule: node features ``x`` (n, ATOM_DIM), directed ``edge_index`` (2, 2E), ``edge_attr``."""

    x: torch.Tensor
    edge_index: torch.Tensor
    edge_attr: torch.Tensor


def mol_to_graph(smiles: str) -> Graph:
    """Convert a SMILES string to a :class:`Graph` (every bond becomes two directed edges)."""
    mol = mol_from_smiles(smiles)
    x = torch.tensor([atom_features(a) for a in mol.GetAtoms()], dtype=torch.float32)
    src, dst, attr = [], [], []
    for bond in mol.GetBonds():
        i, j, f = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), bond_features(bond)
        src += [i, j]
        dst += [j, i]
        attr += [f, f]
    if src:
        edge_index = torch.tensor([src, dst], dtype=torch.long)
        edge_attr = torch.tensor(attr, dtype=torch.float32)
    else:  # single-atom molecules (e.g. methane) have no bonds
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, BOND_DIM), dtype=torch.float32)
    return Graph(x, edge_index, edge_attr)


@dataclass
class GraphBatch:
    """Several molecules merged into one big disconnected graph."""

    x: torch.Tensor
    edge_index: torch.Tensor
    edge_attr: torch.Tensor
    batch: torch.Tensor  # atom -> molecule index
    num_graphs: int


def collate(graphs: list[Graph]) -> GraphBatch:
    """Concatenate graphs, shifting atom indices so edges keep pointing to the right atoms."""
    xs, edges, attrs, batch = [], [], [], []
    offset = 0
    for i, g in enumerate(graphs):
        n = g.x.shape[0]
        xs.append(g.x)
        edges.append(g.edge_index + offset)
        attrs.append(g.edge_attr)
        batch.append(torch.full((n,), i, dtype=torch.long))
        offset += n
    return GraphBatch(torch.cat(xs), torch.cat(edges, dim=1), torch.cat(attrs), torch.cat(batch), len(graphs))


class GraphBatches:
    """Mini-batch provider with the same interface as :class:`training.TabularBatches`."""

    def __init__(self, graphs: list[Graph], y: np.ndarray, batch_size: int, seed: int):
        self.graphs, self.batch_size, self.seed = graphs, batch_size, seed
        self.y = torch.as_tensor(y, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.graphs)

    def train(self, epoch: int):
        gen = torch.Generator().manual_seed(self.seed * 100_003 + epoch)
        perm = torch.randperm(len(self.graphs), generator=gen)
        for start in range(0, len(perm), self.batch_size):
            idx = perm[start : start + self.batch_size]
            yield collate([self.graphs[i] for i in idx.tolist()]), self.y[idx]

    def eval(self):
        for start in range(0, len(self.graphs), 128):
            yield collate(self.graphs[start : start + 128]), self.y[start : start + 128]


class MessagePassingLayer(nn.Module):
    """One round of message passing (see the module docstring for the equations)."""

    def __init__(self, hidden: int, edge_dim: int = BOND_DIM):
        super().__init__()
        self.message = nn.Linear(hidden + edge_dim, hidden)
        self.update = nn.Linear(2 * hidden, hidden)
        self.norm = nn.LayerNorm(hidden)

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        src, dst = edge_index
        msg = torch.relu(self.message(torch.cat([h[src], edge_attr], dim=-1)))  # message along each edge
        agg = torch.zeros_like(h).index_add_(0, dst, msg)                        # sum messages per atom
        new_h = torch.relu(self.update(torch.cat([h, agg], dim=-1)))
        return self.norm(h + new_h)


class MPNN(nn.Module):
    """Message-passing network: atom embedding -> L message-passing layers -> pooling -> MLP head."""

    def __init__(self, hidden: int = 64, layers: int = 3, dropout: float = 0.0):
        super().__init__()
        self.embed = nn.Linear(ATOM_DIM, hidden)
        self.layers = nn.ModuleList([MessagePassingLayer(hidden) for _ in range(layers)])
        self.head = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1)
        )

    def forward(self, g: GraphBatch) -> torch.Tensor:
        h = torch.relu(self.embed(g.x))
        for layer in self.layers:
            h = layer(h, g.edge_index, g.edge_attr)
        sums = torch.zeros(g.num_graphs, h.shape[1], dtype=h.dtype).index_add_(0, g.batch, h)
        counts = torch.bincount(g.batch, minlength=g.num_graphs).clamp(min=1).unsqueeze(-1).to(h.dtype)
        return self.head(torch.cat([sums, sums / counts], dim=-1)).squeeze(-1)
