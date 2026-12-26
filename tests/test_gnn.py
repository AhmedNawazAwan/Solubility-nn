import numpy as np
import torch
from rdkit import Chem

from solubility.gnn import ATOM_DIM, BOND_DIM, MPNN, GraphBatches, collate, mol_to_graph
from solubility.training import predict, train_model


def test_graph_construction_ethanol():
    g = mol_to_graph("CCO")
    assert g.x.shape == (3, ATOM_DIM)
    assert g.edge_index.shape == (2, 4)          # 2 bonds -> 4 directed edges
    assert g.edge_attr.shape == (4, BOND_DIM)


def test_single_atom_molecule_has_no_edges():
    g = mol_to_graph("C")
    assert g.x.shape[0] == 1 and g.edge_index.shape == (2, 0)
    assert MPNN(16, 2)(collate([g])).shape == (1,)


def test_collate_offsets_edges():
    a, b = mol_to_graph("CC"), mol_to_graph("CCO")
    batch = collate([a, b])
    assert batch.num_graphs == 2 and batch.x.shape[0] == 5
    assert batch.edge_index.max().item() == 4
    assert batch.batch.tolist() == [0, 0, 1, 1, 1]


def test_batching_gives_same_output_as_single_graphs():
    torch.manual_seed(0)
    model = MPNN(16, 2).eval()
    graphs = [mol_to_graph(s) for s in ["CCO", "c1ccccc1", "CC(=O)O"]]
    together = model(collate(graphs)).detach()
    separate = torch.cat([model(collate([g])).detach() for g in graphs])
    torch.testing.assert_close(together, separate, atol=1e-5, rtol=1e-5)


def test_prediction_is_invariant_to_atom_ordering():
    """The read-out is permutation invariant: renumbering atoms must not change the prediction."""
    torch.manual_seed(0)
    model = MPNN(16, 3).eval()
    mol = Chem.MolFromSmiles("CC(=O)Nc1ccc(O)cc1")
    order = list(range(mol.GetNumAtoms()))
    np.random.RandomState(0).shuffle(order)
    shuffled = Chem.RenumberAtoms(mol, order)
    p1 = model(collate([mol_to_graph(Chem.MolToSmiles(mol, canonical=False))])).item()
    p2 = model(collate([mol_to_graph(Chem.MolToSmiles(shuffled, canonical=False))])).item()
    assert abs(p1 - p2) < 1e-5


def test_gnn_can_overfit_a_tiny_dataset():
    smiles = ["CCO", "CCCO", "c1ccccc1", "CC(=O)O", "CCN", "C1CCCCC1", "CCCC", "OCCO"]
    y = np.linspace(-2, 2, len(smiles)).astype(np.float32)
    graphs = [mol_to_graph(s) for s in smiles]
    torch.manual_seed(0)
    model = MPNN(32, 2)
    data = GraphBatches(graphs, y, batch_size=4, seed=0)
    result = train_model(model, data, data, lr=3e-3, max_epochs=200, patience=200, seed=0)
    assert result.history["train_loss"][-1] < 0.2 * result.history["train_loss"][0]
    assert np.mean((predict(model, data.eval()) - y) ** 2) < 0.1
