"""Small numerical checks independent of the downloaded datasets."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from torch.nn import functional as F
from local_code.stage_5_code.Method_GCN import Method_GCN
from local_code.stage_5_code.Evaluate_Node_Classification import Evaluate_Node_Classification


class TestGCN(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9)
        torch.set_num_threads(1)
        self.X = torch.randn(4, 3)
        self.A = torch.tensor([[0.5, 0.5, 0., 0.], [0.5, 0.5, 0., 0.],
                               [0., 0., 1., 0.], [0., 0., 0., 1.]]).to_sparse()

    def test_sparse_forward_and_gradients_match_dense_formula(self):
        model = Method_GCN(3, 2, hidden_sizes=(4,), dropout=0)
        model.eval()
        out, embedding = model(self.X, self.A, return_embeddings=True)
        w0, w1 = model.layers
        hidden = F.relu(self.A.to_dense() @ (self.X @ w0.weight.T) + w0.bias)
        expected = self.A.to_dense() @ (hidden @ w1.weight.T) + w1.bias
        torch.testing.assert_close(out, expected)
        torch.testing.assert_close(embedding, hidden)
        actual_grad = torch.autograd.grad(out.square().sum(), tuple(model.parameters()), retain_graph=True)
        dense_grad = torch.autograd.grad(expected.square().sum(), tuple(model.parameters()))
        for actual, reference in zip(actual_grad, dense_grad):
            torch.testing.assert_close(actual, reference)

    def test_only_training_nodes_drive_update_and_best_checkpoint_is_restored(self):
        # Reproduce updates independently, using only the two training labels.
        model = Method_GCN(3, 2, hidden_sizes=(4,), dropout=0)
        reference = Method_GCN(3, 2, hidden_sizes=(4,), dropout=0)
        reference.load_state_dict(model.state_dict())
        data = {"X": self.X, "A": self.A, "idx_train": torch.tensor([0, 2]),
                "train_y": torch.tensor([0, 1]), "idx_val": torch.tensor([1]), "val_y": torch.tensor([1])}
        fit = model.run(data, epochs=12, learning_rate=0.05, weight_decay=0)
        opt = torch.optim.Adam(reference.parameters(), lr=0.05, weight_decay=0)
        states, losses = [], []
        for _ in range(12):
            reference.train()
            opt.zero_grad()
            loss = F.cross_entropy(reference(self.X, self.A)[data["idx_train"]], data["train_y"])
            loss.backward()
            opt.step()
            reference.eval()
            with torch.no_grad():
                losses.append(F.cross_entropy(reference(self.X, self.A)[data["idx_val"]], data["val_y"]).item())
            states.append({k: v.clone() for k, v in reference.state_dict().items()})
        selected = min(range(12), key=losses.__getitem__)
        self.assertEqual(fit["selected_epoch"], selected + 1)
        for k, v in model.state_dict().items():
            torch.testing.assert_close(v, states[selected][k])
        self.assertFalse(model.training)

    def test_metrics_mask_and_known_values(self):
        logits = torch.tensor([[8., 0.], [0., 8.], [8., 0.], [0., 8.]])
        y = torch.tensor([0, 1, 1, 0])
        metrics = Evaluate_Node_Classification().evaluate(logits, y, torch.tensor([0, 1, 2]))
        self.assertEqual(metrics["correct"], 2)
        self.assertAlmostEqual(metrics["accuracy"], 2 / 3)
        self.assertAlmostEqual(metrics["macro_f1"], 2 / 3)
        self.assertEqual(metrics["confusion_matrix"], [[1, 0], [1, 1]])


if __name__ == "__main__":
    unittest.main()
