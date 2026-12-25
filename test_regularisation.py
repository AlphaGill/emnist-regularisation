import unittest
import torch
from analyse import final_rows, select
from regularisation import random_affine, elastic_net_penalty
from train import model


class RegularisationTests(unittest.TestCase):
    def test_identity(self):
        x = torch.rand(12, 784)
        torch.testing.assert_close(x, random_affine(x, 0, 0), atol=1e-5, rtol=0)

    def test_penalty_includes_bias(self):
        layer = torch.nn.Linear(2, 1)
        with torch.no_grad():
            layer.weight.fill_(2)
            layer.bias.fill_(-1)
        self.assertEqual(elastic_net_penalty(layer, 1, 2).item(), 5 + 9)

    def test_architecture(self):
        for augment in (False, True):
            self.assertEqual(model(augment)(torch.rand(4, 784)).shape, (4, 47))

    def test_selection_excludes_follow_up(self):
        rows = final_rows()
        self.assertEqual(len(rows), 16)
        self.assertEqual(select(rows), "dropout0.97_l2_0.0005")
