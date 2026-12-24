import argparse
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ReChorus/src"))
from models.general.FHCL import FHCL, FourierKAN, normalized_bipartite_graph 


class TinyCorpus:
    n_users, n_items = 4, 6
    train_clicked_set = {1: {1, 2}, 2: {2, 3}, 3: {4}}
    data_df = {"train": pd.DataFrame({"user_id": [1, 1, 2, 2, 3], "item_id": [1, 2, 2, 3, 4]})}


class FHCLChecks(unittest.TestCase):
    def test_fourier_kan_is_differentiable(self):
        layer = FourierKAN(8, 2)
        x = torch.randn(5, 8, requires_grad=True)
        layer(x).square().mean().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertTrue(torch.isfinite(layer.weight_cos.grad).all())

    def test_normalized_adjacency_is_symmetric_and_training_only(self):
        a = normalized_bipartite_graph(4, 6, np.array([1, 1, 2]), np.array([1, 2, 3])).to_dense()
        torch.testing.assert_close(a, a.T)
        self.assertGreater(a[1, 4 + 1], 0)
        self.assertEqual(a[3, 4 + 5].item(), 0.)

    def test_model_training_loss_backward_and_cached_inference(self):
        args = argparse.Namespace(emb_size=8, n_layers=1, n_hyperedges=3, kan_grid=1,
                                  contrastive_weight=.5, temperature=.5, denoise_threshold=.7,
                                  vgae_weight=1., denoise_weight=1., reg_weight=1e-5,
                                  cl_batch_size=16, edge_chunk_size=3, generated_edge_ratio=.5,
                                  device=torch.device("cpu"),
                                  model_path="", buffer=0, num_neg=1, dropout=0., test_all=0)
        model = FHCL(args, TinyCorpus())
        batch = {"user_id": torch.tensor([1, 2]), "item_id": torch.tensor([[1, 5], [3, 4]]),
                 "positive_item": torch.tensor([1, 3]), "negative_item": torch.tensor([[5], [4]]), "batch_size": 2}
        model.train()
        prediction = model(batch)["prediction"]
        self.assertEqual(tuple(prediction.shape), (2, 2))
        loss = model.loss(model(batch))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(torch.isfinite(model.edge_networks[0][0].weight.grad).all())
        self.assertGreater(model.fourier[0].weight_cos.grad.abs().sum().item(), 0.)
        self.assertGreater(model.vgae_mean.weight.grad.abs().sum().item(), 0.)
        self.assertGreater(model.hypergraphs['gu'].grad.abs().sum().item(), 0.)
        torch.manual_seed(77)
        canonical = model(batch)
        shuffled_batch = dict(batch, item_id=batch['item_id'].flip(1))
        torch.manual_seed(77)
        shuffled = model(shuffled_batch)
        shuffled['prediction'] = shuffled['prediction'].flip(1)
        torch.testing.assert_close(model.loss(canonical), model.loss(shuffled))
        model.eval()
        one = model(batch)["prediction"]
        two = model(batch)["prediction"]
        torch.testing.assert_close(one, two)
        self.assertTrue(torch.isfinite(one).all())


if __name__ == "__main__":
    unittest.main()
