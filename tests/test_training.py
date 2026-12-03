import numpy as np
import torch

from train import build_optimizer, prior_logits


def test_prior_logits_predict_the_base_rate():
    labels = np.array([[1, 0], [0, 0], [0, 0], [0, 1]], dtype=float)  # rates 0.25 and 0.25
    probs = 1 / (1 + np.exp(-prior_logits(labels)))
    np.testing.assert_allclose(probs, [0.25, 0.25])


def test_prior_logits_stay_finite_for_unseen_types():
    labels = np.zeros((10, 3))
    assert np.isfinite(prior_logits(labels)).all()


class TinyClassifier(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Linear(4, 4)
        self.head = torch.nn.LayerNorm(4)
        self.classifier = torch.nn.Linear(4, 2)


def test_head_gets_its_own_learning_rate_and_no_decay_on_biases():
    model = TinyClassifier()
    optimizer = build_optimizer(model, lr=3e-5, head_lr=1e-3, weight_decay=0.01)

    group_of = {id(p): g for g in optimizer.param_groups for p in g["params"]}
    assert group_of[id(model.model.weight)]["lr"] == 3e-5
    assert group_of[id(model.classifier.weight)]["lr"] == 1e-3
    assert group_of[id(model.head.weight)]["lr"] == 1e-3
    assert group_of[id(model.model.weight)]["weight_decay"] == 0.01
    assert group_of[id(model.model.bias)]["weight_decay"] == 0.0
    assert group_of[id(model.classifier.bias)]["weight_decay"] == 0.0
    assert sum(len(g["params"]) for g in optimizer.param_groups) == len(list(model.parameters()))
