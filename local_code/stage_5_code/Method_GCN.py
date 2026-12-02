"""Full-graph GCN using the team's normalized sparse adjacency and course interface."""

import torch
from torch import nn
from torch.nn import functional as F

from local_code.base_class.method import method


class Method_GCN(method, nn.Module):
    """Each layer computes A_hat @ (H @ W) + b; output contains raw logits.

    A_hat is supplied by Dataset_Loader: D^-1/2 (A + I) D^-1/2.
    Hidden outputs use ReLU; dropout is applied to each layer's input.
    The final hidden output before dropout is the node embedding.
    """

    def __init__(self, input_features, num_classes, hidden_sizes=(16,), dropout=0.5, bias=True):
        method.__init__(self, "GCN", "Sparse graph convolution for node classification")
        nn.Module.__init__(self)
        widths = (input_features, *hidden_sizes, num_classes)
        if not hidden_sizes or any(type(w) is not int or w <= 0 for w in widths):
            raise ValueError("Use positive layer widths and at least one hidden layer")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        self.dropout = dropout
        self.layers = nn.ModuleList(nn.Linear(a, b, bias=bias) for a, b in zip(widths, widths[1:]))
        for layer in self.layers:
            nn.init.xavier_uniform_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

    def forward(self, features, adjacency, return_embeddings=False):
        hidden = features
        embedding = None
        for i, layer in enumerate(self.layers):
            hidden = F.dropout(hidden, p=self.dropout, training=self.training)
            # Add bias AFTER aggregation so degree normalization does not scale it.
            hidden = torch.sparse.mm(adjacency, F.linear(hidden, layer.weight))
            if layer.bias is not None:
                hidden = hidden + layer.bias
            if i < len(self.layers) - 1:
                hidden = F.relu(hidden)
                embedding = hidden
        return (hidden, embedding) if return_embeddings else hidden

    @staticmethod
    def balanced_accuracy(logits, labels):
        """Mean recall over classes present in labels, independent of class counts."""
        counts = torch.bincount(labels, minlength=logits.shape[1])
        correct = torch.bincount(labels[logits.argmax(1) == labels], minlength=logits.shape[1])
        present = counts > 0
        return (correct[present].double() / counts[present]).mean().item()

    @staticmethod
    def balanced_loss(logits, labels):
        """Cross-entropy averaged within each observed class, then equally over classes."""
        losses = F.cross_entropy(logits, labels, reduction="none")
        counts = torch.bincount(labels, minlength=logits.shape[1])
        totals = torch.zeros(logits.shape[1], dtype=losses.dtype, device=losses.device)
        totals.scatter_add_(0, labels, losses)
        return (totals[counts > 0] / counts[counts > 0]).mean().item()

    def run(self, data=None, *, epochs=200, learning_rate=0.01, weight_decay=5e-4,
            weight_decay_scope="all", selection_metric="val_loss"):
        """Fit using train labels only; restore the best validation checkpoint.

        data includes X, A, idx_train, train_y, idx_val, val_y. Test labels are
        deliberately excluded. All nodes' features/edges participate in the
        transductive forward pass. Train()/eval() retain standard PyTorch behavior.
        """
        if data is not None:
            self.data = data
        data = self.data
        if epochs < 1 or learning_rate <= 0 or weight_decay < 0:
            raise ValueError("Invalid optimization settings")
        if selection_metric not in ("val_loss", "val_balanced_accuracy", "val_balanced_loss"):
            raise ValueError("Unknown validation selection metric")
        if weight_decay_scope == "all":
            groups = self.parameters()
        elif weight_decay_scope == "first_layer_weight":
            # Regularize only the input-to-hidden matrix; leave biases and later layers free.
            first = self.layers[0].weight
            groups = [{"params": [first], "weight_decay": weight_decay},
                      {"params": [p for p in self.parameters() if p is not first], "weight_decay": 0.0}]
        else:
            raise ValueError("weight_decay_scope must be all or first_layer_weight")
        optimizer = torch.optim.Adam(groups, lr=learning_rate, weight_decay=weight_decay)
        history, best_state, best_epoch = [], None, None
        best_score, best_loss = -float("inf"), None
        for epoch in range(1, epochs + 1):
            self.train()
            optimizer.zero_grad(set_to_none=True)
            logits = self(data["X"], data["A"])
            loss = F.cross_entropy(logits[data["idx_train"]], data["train_y"])
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")
            loss.backward()
            optimizer.step()

            # Both curves use post-update weights with dropout disabled.
            self.eval()
            with torch.no_grad():
                logits = self(data["X"], data["A"])
                row = {"epoch": epoch, "optimization_loss": loss.item()}
                for split in ("train", "val"):
                    values = logits[data[f"idx_{split}"]]
                    truth = data[f"{split}_y"]
                    row[f"{split}_loss"] = F.cross_entropy(values, truth).item()
                    row[f"{split}_accuracy"] = (values.argmax(1) == truth).float().mean().item()
                    row[f"{split}_balanced_accuracy"] = self.balanced_accuracy(values, truth)
                    row[f"{split}_balanced_loss"] = self.balanced_loss(values, truth)
            if not all(torch.isfinite(torch.tensor(v)) for v in row.values()):
                raise RuntimeError("Non-finite evaluation metric")
            history.append(row)
            score = -row[selection_metric] if selection_metric.endswith("loss") else row[selection_metric]
            if score > best_score:
                best_score, best_loss, best_epoch = score, row["val_loss"], epoch
                best_state = {k: v.detach().cpu().clone() for k, v in self.state_dict().items()}
        self.load_state_dict(best_state)
        self.eval()
        return {"history": history, "selected_epoch": best_epoch, "validation_loss": best_loss}
