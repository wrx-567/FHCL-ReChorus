import argparse
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

from test_fhcl import TinyCorpus

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'ReChorus/src'))
from models.general.FHCL import FHCL


def tiny_model():
    parser = argparse.ArgumentParser()
    FHCL.parse_model_args(parser)
    args = parser.parse_args(['--emb_size', '8', '--n_layers', '1', '--n_hyperedges', '3'])
    args.device = torch.device('cpu')
    return FHCL(args, TinyCorpus())


class RepairedFHCLTests(unittest.TestCase):
    def test_difficult_bpr_sample_has_nonzero_gradient(self):
        scores = torch.tensor([[-25., 0.]], requires_grad=True)
        loss = FHCL._bpr(scores)
        loss.backward()
        self.assertAlmostEqual(loss.item(), 25., places=5)
        self.assertAlmostEqual(scores.grad[0, 0].item(), -1., places=5)
        self.assertAlmostEqual(scores.grad[0, 1].item(), 1., places=5)

    def test_single_negative_bpr_matches_unclamped_definition(self):
        scores = torch.tensor([[.5, -.3], [-1., 2.]], dtype=torch.float64)
        expected = -F.logsigmoid(scores[:, 0]-scores[:, 1]).mean()
        torch.testing.assert_close(FHCL._bpr(scores), expected)

    def test_gaussian_kl_is_dimension_invariant_and_excludes_padding(self):
        mean = torch.tensor([[999., 999.], [.2, -.1], [.5, .3]])
        logstd = torch.tensor([[30., 30.], [-2., -.5], [.1, -.3]])
        valid = torch.tensor([[0.], [1.], [1.]])
        kl = FHCL._gaussian_kl(mean, logstd, valid)
        expected = .5*(mean[1:].square()+(2*logstd[1:]).exp()-1-2*logstd[1:])
        torch.testing.assert_close(kl, expected.mean())
        torch.testing.assert_close(kl, FHCL._gaussian_kl(mean.repeat(1, 4), logstd.repeat(1, 4), valid))
        zero = torch.zeros(3, 2)
        self.assertEqual(FHCL._gaussian_kl(zero, zero, valid).item(), 0.)

    def test_eval_gate_matches_zero_noise_training_relaxation(self):
        logits = torch.tensor([-2., -.5, 0., .5, 2.])
        with patch('torch.rand_like', return_value=torch.full_like(logits, .5)):
            train, train_active = FHCL._hard_concrete(logits, True)
        evaluation, eval_active = FHCL._hard_concrete(logits, False)
        torch.testing.assert_close(train, evaluation)
        torch.testing.assert_close(train_active, eval_active)
        self.assertTrue(((evaluation > 0) & (evaluation < 1)).any())

    def test_gate_l0_gradient_encourages_sparsity(self):
        logits = torch.tensor([-.5, .5], requires_grad=True)
        _, active = FHCL._hard_concrete(logits, False)
        active.mean().backward()
        self.assertTrue((logits.grad > 0).all())

    def test_optimizer_has_no_additional_weight_decay(self):
        model = tiny_model()
        groups = model.customize_parameters()
        optimizer = torch.optim.Adam(groups, lr=.001, weight_decay=123.)
        self.assertTrue(all(group['weight_decay'] == 0. for group in optimizer.param_groups))
        self.assertEqual(sum(len(group['params']) for group in groups), len(list(model.parameters())))

    def test_initial_kl_and_gate_penalty_are_bounded_under_defaults(self):
        model = tiny_model()
        model.train()
        feed = {'user_id': torch.tensor([1, 2]), 'item_id': torch.tensor([[1, 5], [3, 4]]),
                'positive_item': torch.tensor([1, 3]), 'negative_item': torch.tensor([[5], [4]]), 'batch_size': 2}
        out = model(feed)
        components = model.loss_components(out)
        torch.testing.assert_close(sum(components.values()), model.loss(out))
        self.assertLess(components['kl'].item(), .05)
        self.assertLessEqual(components['expected_l0'].item(), .00101)
        stats = model.training_diagnostics()
        self.assertEqual(set(stats['weighted_losses_mean']), set(components))
        self.assertEqual(len(stats['last_training_gates']), 1)
        self.assertGreater(stats['last_training_gates'][0]['deterministic_nonzero_fraction'], .95)


class RunIdentityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location('repaired_experiment_driver', ROOT / 'run_experiments.py')
        cls.driver = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.driver)

    def test_receipt_requires_matching_code_identity_and_checkpoint_content(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            weights, log = root/'model.pt', root/'train.txt'
            weights.write_bytes(b'known checkpoint')
            log.write_text(' BEGIN: demo\n END: complete', encoding='utf-8')
            command = ['python', 'main.py']
            prior = {'identity': 'code1', 'command': command,
                     'checkpoint_sha256': self.driver.file_sha256(weights), 'log_sha256': self.driver.file_sha256(log)}
            self.assertTrue(self.driver.receipt_matches(prior, 'code1', command, weights, log))
            self.assertFalse(self.driver.receipt_matches(prior, 'different code', command, weights, log))
            weights.write_bytes(b'changed checkpoint')
            self.assertFalse(self.driver.receipt_matches(prior, 'code1', command, weights, log))

    def test_identity_changes_with_dataset_content(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'ReChorus/src').mkdir(parents=True)
            (root/'ReChorus/data/demo').mkdir(parents=True)
            (root/'configs').mkdir()
            (root/'configs/experiment.json').write_text('{}')
            (root/'run_experiments.py').write_text('# fixture')
            source = root/'ReChorus/src/model.py'
            source.write_text('# v1')
            data = root/'ReChorus/data/demo/train.csv'
            data.write_text('original data')
            identity = self.driver.experiment_identity(root, 'demo', 'FHCL', {}, [])
            data.write_text('changed data')
            self.assertNotEqual(identity, self.driver.experiment_identity(root, 'demo', 'FHCL', {}, []))
            data.write_text('original data')
            source.write_text('# changed code')
            self.assertNotEqual(identity, self.driver.experiment_identity(root, 'demo', 'FHCL', {}, []))


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
