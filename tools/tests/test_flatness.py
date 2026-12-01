import ast
from copy import deepcopy
from pathlib import Path
import random
import sys
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(TOOLS.parent))
from Lib.flatness import flatness_discrepancy
from fedlab.utils.serialization import SerializationTool


class ScalarClassifier(nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(float(weight)))

    def forward(self, inputs):
        logits = self.weight * inputs
        return torch.cat((logits, torch.zeros_like(logits)), dim=1)


class RandomDataset(TensorDataset):
    def __getitem__(self, index):
        random.random()
        np.random.random()
        torch.rand(())
        return super().__getitem__(index)


class FlatnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    @staticmethod
    def loader(count, batch_size):
        return DataLoader(TensorDataset(torch.ones(count, 1),
                                       torch.zeros(count, dtype=torch.long)),
                          batch_size=batch_size, shuffle=count > 0)

    @staticmethod
    def exact_sharpness(weight, rho):
        # With positive inputs and label 0, worst loss is exactly at w - rho.
        return (F.softplus(torch.tensor(-(weight - rho)))
                - F.softplus(torch.tensor(-weight))).item()

    def test_matches_exact_maximum_and_sample_weighting(self):
        rho = 0.2
        local = [ScalarClassifier(-1), ScalarClassifier(2)]
        model = ScalarClassifier((3 * -1 + 5 * 2) / 8)
        metrics = flatness_discrepancy(
            model, [SerializationTool.serialize_model(m) for m in local],
            [self.loader(3, 2), self.loader(5, 3)], rho=rho, steps=10)
        expected_global = self.exact_sharpness(model.weight.item(), rho)
        expected_local = (3 * self.exact_sharpness(-1., rho)
                          + 5 * self.exact_sharpness(2., rho)) / 8
        self.assertAlmostEqual(metrics['global_sharpness'], expected_global, places=6)
        self.assertAlmostEqual(metrics['local_sharpness'], expected_local, places=6)
        self.assertAlmostEqual(metrics['flatness_discrepancy'],
                               abs(expected_global - expected_local), places=6)
        self.assertEqual(metrics['flatness_num_samples'], 8)
        self.assertEqual(metrics['flatness_num_clients'], 2)

    def test_zero_radius_and_identical_models(self):
        model = ScalarClassifier(1)
        weights = [SerializationTool.serialize_model(model)] * 2
        loaders = [self.loader(3, 2), self.loader(5, 3)]
        for rho in (0, 0.2):
            metrics = flatness_discrepancy(model, weights, loaders, rho, steps=1)
            self.assertAlmostEqual(metrics['flatness_discrepancy'], 0, places=6)
            if rho == 0:
                self.assertEqual(metrics['global_sharpness'], 0)

    def test_preserves_training_state_and_rng(self):
        model = nn.Sequential(nn.Linear(1, 2), nn.BatchNorm1d(2), nn.Dropout())
        model.train()
        model[1].eval()  # Preserve mixed module modes as well.
        for parameter in model.parameters():
            parameter.grad = torch.ones_like(parameter)
        before_state = deepcopy(model.state_dict())
        before_grads = [p.grad.clone() for p in model.parameters()]
        before_modes = [module.training for module in model.modules()]
        generator = torch.Generator().manual_seed(42)
        loader = DataLoader(RandomDataset(torch.ones(4, 1),
                                          torch.zeros(4, dtype=torch.long)),
                            batch_size=2, shuffle=True, generator=generator)
        python_state = random.getstate()
        numpy_state = np.random.get_state()
        torch_state = torch.get_rng_state()
        generator_state = generator.get_state()
        flatness_discrepancy(model, [SerializationTool.serialize_model(model)],
                             [loader], rho=0.2, steps=2)
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, before_state[key], rtol=0, atol=0)
        for parameter, gradient in zip(model.parameters(), before_grads):
            torch.testing.assert_close(parameter.grad, gradient, rtol=0, atol=0)
        self.assertEqual([module.training for module in model.modules()], before_modes)
        self.assertEqual(random.getstate(), python_state)
        current_numpy = np.random.get_state()
        np.testing.assert_array_equal(current_numpy[1], numpy_state[1])
        self.assertEqual(current_numpy[0], numpy_state[0])
        self.assertEqual(current_numpy[2:], numpy_state[2:])
        self.assertTrue(torch.equal(torch.get_rng_state(), torch_state))
        self.assertTrue(torch.equal(generator.get_state(), generator_state))

    def test_rejects_empty_or_mismatched_clients(self):
        model = ScalarClassifier(1)
        for weights, loaders in (([], []), ([], [self.loader(1, 1)]),
                                 ([SerializationTool.serialize_model(model)],
                                  [self.loader(0, 1)])):
            with self.assertRaises(ValueError):
                flatness_discrepancy(model, weights, loaders, rho=0.2)

    def test_main_loop_schedule_and_logging(self):
        tree = ast.parse((TOOLS / 'main.py').read_text())
        loop = next(node for node in tree.body if isinstance(node, ast.While))
        code = compile(ast.Module(body=[loop], type_ignores=[]), 'main.py', 'exec')

        class Handler:
            round = 498
            cuda = False
            c = 0.1
            norm_grad = 0.3
            model = ScalarClassifier(1)
            _model = model
            @property
            def if_stop(self):
                return self.round > 1001
            @property
            def downlink_package(self):
                return [None, None, self.c]
            def sample_clients(self):
                return [0]
            def load(self, pack):
                self.c = 0.9

        for every, algorithm in ((500, 'fedgf'), (0, 'fedgf'), (500, 'fedavg')):
            handler = Handler()
            logged, measured = [], []
            def measure(*a, **kw):
                measured.append(handler.round)
                return {'flatness_discrepancy': 0.2}
            namespace = {
                'args': SimpleNamespace(alg=algorithm, wandb_project_name='cifar',
                                        avg_test=False, com_round=10000,
                                        flatness_every=every, flatness_rho=0.02,
                                        flatness_steps=1, seed=0),
                'handler': handler,
                'trainer': SimpleNamespace(local_process=lambda *a: None,
                                            uplink_package=[[None]]),
                'wandb_dict': {}, 'eval_every': 800,
                'val_eval': lambda *a: (0.5, 0.6),
                'evaluate': lambda *a: (0.7, 0.8),
                'nn': SimpleNamespace(CrossEntropyLoss=lambda: None),
                'train_dataset': SimpleNamespace(get_dataloader=lambda *a: None),
                'test_loader': None, 'accuracy': [], 'val_accuracy': [],
                'flatness_discrepancy': lambda *a, **kw: {
                    **measure(*a, **kw), 'flatness_time': 1.0},
                'wandb': SimpleNamespace(log=lambda data, step:
                                         logged.append((step, dict(data)))),
                'print': lambda *a, **kw: None,
            }
            exec(code, namespace)
            self.assertEqual(measured, [500, 1000] if every and algorithm == 'fedgf' else [])
            self.assertEqual([step for step, _ in logged],
                             list(range(498, 1002)) if algorithm == 'fedgf' else [800])
            self.assertEqual([step for step, data in logged if 'test acc.' in data], [800])
            if algorithm == 'fedgf':
                self.assertEqual(logged[0][1]['c_used'], 0.1)
                self.assertEqual(logged[0][1]['c'], 0.9)
                self.assertEqual(logged[0][1]['norm_grad'], 0.3)


if __name__ == '__main__':
    unittest.main()
