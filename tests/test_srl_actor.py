"""Actor gradients, frozen buffers, and synthetic/actual checkpoint integration."""

from copy import deepcopy
from datetime import datetime
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch_geometric.nn import GATv2Conv

from srl.construct_srl_schedule import _demo_problem, construct_schedule
from gnn_models.link_value_prediction import SimpleLinkValuePredictor
from rl.actor import DEFAULT_CHECKPOINT, load_pretrained_bundle
from rl.scheduling_env import SchedulingEnv


def assert_complete_feasible(test, schedule):
    problem = schedule.get_problem()
    test.assertEqual(schedule.get_scheduled(), set(range(problem.n_jobs)))
    for job in range(problem.n_jobs):
        for predecessor in problem.graph.get_predecessors(job):
            test.assertLessEqual(schedule.get_scheduled_end_time(predecessor), schedule.get_scheduled_start_time(job))
    for sequence in schedule.get_execution_orders():
        for left, right in zip(sequence, sequence[1:]):
            test.assertLessEqual(schedule.get_scheduled_end_time(left), schedule.get_scheduled_start_time(right))


class ActorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.directory = tempfile.TemporaryDirectory(prefix="srl_actor_tests_")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            model = SimpleLinkValuePredictor(GATv2Conv, 12, 8, 8, 2, edge_dim=6, heads=2)
        cls.checkpoint = {
            "model_name": "SimpleLinkValuePredictor", "config": model.config,
            "model_state_dict": model.state_dict(), "metric": np.float64(0.75),
        }
        cls.path = Path(cls.directory.name) / "synthetic.pth"
        torch.save(cls.checkpoint, cls.path)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        self.actor, self.buffers = load_pretrained_bundle(self.path)
        self.graph = SchedulingEnv().reset(_demo_problem())

    def test_loads_saved_configuration_into_independent_models(self):
        self.assertEqual(self.actor.model.config, self.checkpoint["config"])
        self.assertFalse(self.actor.training)
        self.assertTrue(all(p.requires_grad for p in self.actor.parameters()))
        self.assertFalse(any(p.requires_grad for p in self.buffers.parameters()))
        for actor_parameter, buffer_parameter in zip(self.actor.parameters(), self.buffers.parameters()):
            torch.testing.assert_close(actor_parameter, buffer_parameter)
            self.assertNotEqual(actor_parameter.data_ptr(), buffer_parameter.data_ptr())

    def test_raw_outputs_and_pair_order_match_underlying_model(self):
        src, dst = self.graph.edges_eval_index
        with torch.no_grad():
            z = self.actor.model(self.graph.x, self.graph.edge_index, edge_attr=self.graph.edge_attr)
            theta, values = self.actor.model.score_and_value(z[src], z[dst])
        torch.testing.assert_close(self.actor.edge_scores(self.graph), theta)
        torch.testing.assert_close(self.buffers.predict(self.graph), (values > 0.5).long())
        permutation = torch.tensor([3, 1, 0, 2])
        graph = self.graph.clone()
        graph.edges_eval_index = graph.edges_eval_index[:, permutation]
        torch.testing.assert_close(self.actor(graph), theta[permutation])
        torch.testing.assert_close(self.buffers(graph), (values[permutation] > 0.5).long())

    def test_gradients_reach_encoder_and_utility_head_only(self):
        theta = self.actor.edge_scores(self.graph)
        self.assertTrue(theta.requires_grad)
        theta.sum().backward()
        for parameter in self.actor.model.convs[0].parameters():
            if parameter.grad is not None:
                self.assertTrue(torch.isfinite(parameter.grad).all().item())
        encoder_grad = self.actor.model.convs[0].lin_l.weight.grad
        self.assertIsNotNone(encoder_grad)
        self.assertGreater(encoder_grad.abs().sum().item(), 0)
        output_bias_grad = self.actor.model.edge_mlp[-1].bias.grad
        self.assertGreater(output_bias_grad[0].abs().item(), 0)
        self.assertEqual(output_bias_grad[1].item(), 0)
        self.assertTrue(all(p.grad is None for p in self.buffers.parameters()))

    def test_actor_update_does_not_change_frozen_parameters_or_buffers(self):
        before_buffers = self.buffers.predict(self.graph)
        before_frozen = {name: value.clone() for name, value in self.buffers.state_dict().items()}
        before_actor = self.actor.model.convs[0].lin_l.weight.detach().clone()
        optimizer = torch.optim.SGD(self.actor.parameters(), lr=0.01)
        optimizer.zero_grad()
        self.actor.edge_scores(self.graph).sum().backward()
        optimizer.step()
        self.assertFalse(torch.equal(before_actor, self.actor.model.convs[0].lin_l.weight))
        torch.testing.assert_close(self.buffers.predict(self.graph), before_buffers)
        for name, value in self.buffers.state_dict().items():
            torch.testing.assert_close(value, before_frozen[name], rtol=0, atol=0)
        self.assertTrue(all(p.grad is None for p in self.buffers.parameters()))

    def test_frozen_policy_retains_eval_mode_when_parent_trains(self):
        self.buffers.train()
        nn.ModuleList([self.actor, self.buffers]).train()
        self.assertTrue(self.actor.training)
        self.assertTrue(all(not module.training for module in self.buffers.modules()))
        self.assertFalse(self.buffers.predict(self.graph).requires_grad)

    def test_buffer_threshold_is_strictly_greater_than_half(self):
        output = self.buffers.model.edge_mlp[-1]
        with torch.no_grad():
            output.weight.zero_()
            output.bias.zero_()
            output.bias[1] = 0.5
        torch.testing.assert_close(self.buffers.predict(self.graph), torch.zeros(4, dtype=torch.long))
        with torch.no_grad():
            output.bias[1] = 0.5001
        torch.testing.assert_close(self.buffers.predict(self.graph), torch.ones(4, dtype=torch.long))

    def test_forward_does_not_mutate_observation(self):
        original = self.graph.clone()
        self.actor.edge_scores(self.graph)
        self.buffers.predict(self.graph)
        for name in ("x", "edge_index", "edge_attr", "edges_eval_index"):
            torch.testing.assert_close(getattr(self.graph, name), getattr(original, name))
            self.assertEqual(getattr(self.graph, name).device.type, "cpu")

    def test_relative_checkpoint_path_is_project_root_relative(self):
        with patch("rl.actor.PROJECT_ROOT", Path(self.directory.name)):
            actor, buffers = load_pretrained_bundle("synthetic.pth")
        self.assertEqual(actor.model.config, self.actor.model.config)
        torch.testing.assert_close(buffers.predict(self.graph), self.buffers.predict(self.graph))

    def test_loading_does_not_change_global_allowlist_or_checkpoint(self):
        before_globals = set(torch.serialization.get_safe_globals())
        before_bytes = self.path.read_bytes()
        load_pretrained_bundle(self.path)
        self.assertEqual(set(torch.serialization.get_safe_globals()), before_globals)
        self.assertEqual(self.path.read_bytes(), before_bytes)

    def test_incompatible_checkpoints_fail_clearly(self):
        variants = [
            {**self.checkpoint, "model_name": "OtherPredictor"},
            {**self.checkpoint, "config": None},
            {**self.checkpoint, "config": {}},
            {**self.checkpoint, "model_state_dict": None},
        ]
        for key, value in (("in_dim", 11), ("edge_dim", 5), ("conv_class", "GATConv"),
                           ("heads", 0), ("num_layers", 1), ("out_dim", 9)):
            variants.append({**self.checkpoint, "config": {**self.checkpoint["config"], key: value}})
        missing_weight = deepcopy(self.checkpoint)
        missing_weight["model_state_dict"].pop("edge_mlp.2.bias")
        variants.append(missing_weight)
        unexpected_weight = deepcopy(self.checkpoint)
        unexpected_weight["model_state_dict"]["unexpected"] = torch.ones(1)
        variants.append(unexpected_weight)
        path = Path(self.directory.name) / "invalid.pth"
        for checkpoint in variants:
            with self.subTest(config=checkpoint.get("config")):
                torch.save(checkpoint, path)
                with self.assertRaises(ValueError):
                    load_pretrained_bundle(path)
        with self.assertRaises(FileNotFoundError):
            load_pretrained_bundle(Path(self.directory.name) / "missing.pth")

    def test_unsupported_pickle_metadata_is_rejected(self):
        path = Path(self.directory.name) / "unsupported.pth"
        torch.save({**self.checkpoint, "unsupported": datetime(2026, 1, 1)}, path)
        with self.assertRaisesRegex(ValueError, "unsupported metadata"):
            load_pretrained_bundle(path)

    def test_invalid_graph_features_and_nonfinite_outputs(self):
        for name, value in (("x", torch.zeros(6, 11)), ("edge_attr", torch.zeros(14, 5)),
                            ("edges_eval_index", torch.empty((2, 0), dtype=torch.long))):
            graph = self.graph.clone()
            setattr(graph, name, value)
            with self.subTest(attribute=name):
                with self.assertRaises(ValueError):
                    self.actor.edge_scores(graph)
        with torch.no_grad():
            self.buffers.model.edge_mlp[-1].bias[1] = float("nan")
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            self.buffers.predict(self.graph)

    def test_complete_schedule_and_actor_mode_restoration(self):
        self.actor.train()
        schedule = construct_schedule(_demo_problem(), self.actor, self.buffers)
        assert_complete_feasible(self, schedule)
        self.assertTrue(self.actor.training)
        self.assertTrue(all(p.grad is None for p in self.actor.parameters()))
        self.assertFalse(self.buffers.training)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_models_accept_cpu_observations_without_mutation(self):
        actor, buffers = load_pretrained_bundle(self.path, device="cuda")
        self.assertEqual(actor.edge_scores(self.graph).device.type, "cuda")
        self.assertEqual(buffers.predict(self.graph).device.type, "cuda")
        self.assertEqual(self.graph.x.device.type, "cpu")
        assert_complete_feasible(self, construct_schedule(_demo_problem(), actor, buffers))


@unittest.skipUnless(DEFAULT_CHECKPOINT.is_file(), "Pretrained checkpoint is not available")
class ActualCheckpointTests(unittest.TestCase):
    def test_actual_checkpoint_loads_builds_schedule_and_preserves_frozen_policy(self):
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            actor, buffers = load_pretrained_bundle()
            graph = SchedulingEnv().reset(_demo_problem())
            self.assertEqual(actor.model.config["in_dim"], 12)
            self.assertEqual(actor.model.config["edge_dim"], 6)
            expected_buffers = buffers.predict(graph)
            before_frozen = {name: value.clone() for name, value in buffers.state_dict().items()}
            schedule = construct_schedule(_demo_problem(), actor, buffers)
            assert_complete_feasible(self, schedule)
            # Exercise a real actor update without writing any checkpoint.
            optimizer = torch.optim.SGD(actor.parameters(), lr=1e-5)
            optimizer.zero_grad()
            actor.edge_scores(graph).sum().backward()
            encoder_gradient = actor.model.convs[0].lin_l.weight.grad
            self.assertIsNotNone(encoder_gradient)
            self.assertTrue(torch.isfinite(encoder_gradient).all().item())
            self.assertGreater(encoder_gradient.abs().sum().item(), 0)
            optimizer.step()
            torch.testing.assert_close(buffers.predict(graph), expected_buffers)
            for name, value in buffers.state_dict().items():
                torch.testing.assert_close(value, before_frozen[name], rtol=0, atol=0)
            self.assertTrue(all(p.grad is None for p in buffers.parameters()))
        finally:
            torch.set_num_threads(previous_threads)


if __name__ == "__main__":
    unittest.main()
