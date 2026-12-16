"""Seed isolation, actor/buffer independence, inference persistence, and rollouts."""

from datetime import datetime
import hashlib
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch_geometric.data import Data
from torch_geometric.nn import GATv2Conv

from gnn_models.link_value_prediction import SimpleLinkValuePredictor
from rl.policy_factory import ZeroBufferPolicy, build_policy, load_policy, save_policy
from rl.scheduling_env import SchedulingEnv
from srl.construct_srl_schedule import _demo_problem, construct_schedule
from tests.test_srl_actor import assert_complete_feasible


def write_checkpoint(path):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        model = SimpleLinkValuePredictor(GATv2Conv, 12, 8, 8, 2, edge_dim=6, heads=2)
    torch.save({"model_name": "SimpleLinkValuePredictor", "config": model.config,
                "model_state_dict": model.state_dict(), "metric": 0.75}, path)
    return path


class PolicyFactoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.directory = tempfile.TemporaryDirectory(prefix="srl_policy_")
        cls.root = Path(cls.directory.name)
        cls.source = write_checkpoint(cls.root / "source.pth")
        cls.graph = SchedulingEnv().reset(_demo_problem())

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()
        torch.set_num_threads(cls.previous_threads)

    def policy(self, init="scratch", buffers="pretrained", seed=3, checkpoint=None):
        return build_policy(init, buffers, seed, self.source if checkpoint is None else checkpoint)

    def test_same_seed_repeats_and_different_seeds_change_encoder_and_head(self):
        a, b, c = self.policy(), self.policy(), self.policy(seed=4)
        self.assertEqual(a.fingerprints(), b.fingerprints())
        self.assertNotEqual(a.fingerprints()["actor"], c.fingerprints()["actor"])
        self.assertFalse(torch.equal(a.actor.model.convs[0].lin_l.weight, c.actor.model.convs[0].lin_l.weight))
        self.assertFalse(torch.equal(a.actor.model.edge_mlp[0].weight, c.actor.model.edge_mlp[0].weight))
        self.assertEqual(a.actor.model.config, c.actor.model.config)

    def test_coaml_weights_are_strictly_loaded_and_seed_independent(self):
        a, b = self.policy(init="coaml"), self.policy(init="coaml", seed=99)
        checkpoint = torch.load(self.source, weights_only=True)
        for key, value in checkpoint["model_state_dict"].items():
            torch.testing.assert_close(a.actor.model.state_dict()[key], value, rtol=0, atol=0)
        self.assertEqual(a.fingerprints(), b.fingerprints())
        self.assertEqual(a.metadata["model_config"], checkpoint["config"])
        self.assertEqual(a.metadata["source_checkpoint_sha256"], hashlib.sha256(self.source.read_bytes()).hexdigest())

    def test_scratch_uses_source_architecture_without_transferring_source_weights(self):
        original = self.policy()
        payload = torch.load(self.source, weights_only=True)
        payload["model_state_dict"] = {key: value + 1 for key, value in payload["model_state_dict"].items()}
        alternate = self.root / "altered_source.pth"
        torch.save(payload, alternate)
        changed = self.policy(checkpoint=alternate)
        self.assertEqual(original.fingerprints()["actor"], changed.fingerprints()["actor"])
        self.assertNotEqual(original.fingerprints()["buffers"], changed.fingerprints()["buffers"])
        self.assertNotEqual(original.metadata["source_checkpoint_sha256"], changed.metadata["source_checkpoint_sha256"])

    def test_initialization_preserves_python_numpy_cpu_rng_and_does_not_seed_cuda(self):
        cpu, numpy_state, python_state = torch.get_rng_state().clone(), np.random.get_state(), random.getstate()
        with patch("torch.cuda.manual_seed_all", side_effect=AssertionError("Do not reseed CUDA")):
            for init in ("scratch", "coaml"):
                for buffers in ("pretrained", "zero"):
                    self.policy(init=init, buffers=buffers)
        torch.testing.assert_close(torch.get_rng_state(), cpu, rtol=0, atol=0)
        after = np.random.get_state()
        self.assertEqual(after[0], numpy_state[0])
        np.testing.assert_array_equal(after[1], numpy_state[1])
        self.assertEqual(after[2:], numpy_state[2:])
        self.assertEqual(random.getstate(), python_state)

    def test_frozen_buffers_match_across_initializations_and_share_no_storage(self):
        policies = [self.policy(), self.policy(seed=5), self.policy(init="coaml")]
        buffer_hash = policies[0].fingerprints()["buffers"]
        occupied = set()
        for policy in policies:
            self.assertEqual(policy.fingerprints()["buffers"], buffer_hash)
            self.assertFalse(any(p.requires_grad for p in policy.buffer_policy.parameters()))
            pointers = {p.data_ptr() for p in policy.actor.parameters()} | {p.data_ptr() for p in policy.buffer_policy.parameters()}
            self.assertFalse(pointers & occupied)
            occupied |= pointers
            self.assertFalse({p.data_ptr() for p in policy.actor.parameters()} &
                             {p.data_ptr() for p in policy.buffer_policy.parameters()})
            torch.testing.assert_close(policy.buffer_policy.predict(self.graph), policies[0].buffer_policy.predict(self.graph))

    def test_actor_gradient_update_preserves_frozen_parameters(self):
        policy = self.policy()
        before = policy.fingerprints()
        optimizer = torch.optim.SGD(policy.actor.parameters(), lr=0.01)
        optimizer.zero_grad()
        policy.actor.edge_scores(self.graph).sum().backward()
        optimizer.step()
        self.assertNotEqual(policy.fingerprints()["actor"], before["actor"])
        self.assertEqual(policy.fingerprints()["buffers"], before["buffers"])
        self.assertTrue(all(p.grad is None for p in policy.buffer_policy.parameters()))

    def test_zero_buffers_are_parameter_free_binary_aligned_and_always_eval(self):
        policy = self.policy(buffers="zero")
        zeros = policy.buffer_policy.predict(self.graph)
        self.assertEqual(list(policy.buffer_policy.parameters()), [])
        self.assertEqual(zeros.dtype, torch.long)
        self.assertEqual(zeros.shape, (self.graph.edges_eval_index.shape[1],))
        self.assertTrue((zeros == 0).all().item())
        self.assertFalse(zeros.requires_grad)
        nn.ModuleList([policy.actor, policy.buffer_policy]).train()
        self.assertFalse(policy.buffer_policy.training)
        graph = self.graph.clone()
        graph.edges_eval_index = graph.edges_eval_index[:, torch.tensor([3, 1, 0, 2])]
        torch.testing.assert_close(policy.buffer_policy.predict(graph), zeros)
        for pairs in (None, torch.zeros((2, 0), dtype=torch.long), torch.zeros((3, 1), dtype=torch.long), torch.zeros((2, 1))):
            with self.subTest(pairs=pairs), self.assertRaises(ValueError):
                ZeroBufferPolicy().predict(Data(edges_eval_index=pairs))

    def test_all_initialization_buffer_combinations_construct_feasible_schedules(self):
        for init in ("scratch", "coaml"):
            for buffers in ("pretrained", "zero"):
                with self.subTest(init=init, buffers=buffers):
                    policy = self.policy(init, buffers)
                    before = policy.fingerprints()
                    policy.actor.train()
                    schedule = construct_schedule(_demo_problem(), policy.actor, policy.buffer_policy)
                    assert_complete_feasible(self, schedule)
                    self.assertTrue(policy.actor.training)
                    self.assertEqual(policy.fingerprints(), before)

    def test_metadata_is_an_independent_snapshot(self):
        policy = self.policy()
        changed = policy.metadata
        changed["seed"] = 100
        changed["model_config"]["hid_dim"] = 999
        self.assertEqual(policy.metadata["seed"], 3)
        self.assertEqual(policy.metadata["model_config"]["hid_dim"], 8)

    def test_invalid_modes_seeds_and_checkpoint_are_rejected(self):
        for kwargs in ({"init_mode": "bad"}, {"buffer_mode": "bad"}, {"seed": -1}, {"seed": True},
                       {"seed": 0.5}, {"seed": 2**63}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                build_policy(checkpoint_path=self.source, **kwargs)
        bad = self.root / "bad_source.pth"
        torch.save({"model_name": "wrong"}, bad)
        with self.assertRaises(ValueError):
            self.policy(checkpoint=bad)

    def test_roundtrip_scores_buffers_metadata_and_provenance_for_all_modes(self):
        for init in ("scratch", "coaml"):
            for buffers in ("pretrained", "zero"):
                policy = self.policy(init, buffers)
                output = self.root / f"roundtrip_{init}_{buffers}.pt"
                provenance = {"dataset_manifest_sha256": "fixture", "instance_ids": ["test"]}
                save_policy(policy, output, provenance=provenance)
                with patch("rl.policy_factory.load_pretrained_bundle", side_effect=AssertionError("Self-contained bundle")):
                    restored = load_policy(output)
                self.assertEqual(restored.fingerprints(), policy.fingerprints())
                self.assertEqual(restored.metadata, policy.metadata)
                self.assertEqual(restored.provenance, provenance)
                torch.testing.assert_close(restored.actor.edge_scores(self.graph), policy.actor.edge_scores(self.graph), rtol=0, atol=0)
                torch.testing.assert_close(restored.buffer_policy.predict(self.graph), policy.buffer_policy.predict(self.graph), rtol=0, atol=0)
                self.assertTrue(all(p.requires_grad for p in restored.actor.parameters()))
                self.assertFalse(any(p.requires_grad for p in restored.buffer_policy.parameters()))
                self.assertFalse(restored.actor.training)
                self.assertFalse({p.data_ptr() for p in restored.actor.parameters()} & {p.data_ptr() for p in policy.actor.parameters()})
                assert_complete_feasible(self, construct_schedule(_demo_problem(), restored.actor, restored.buffer_policy))

    def test_policy_persistence_never_overwrites_existing_files(self):
        policy = self.policy()
        before = self.source.read_bytes()
        with self.assertRaises(FileExistsError):
            save_policy(policy, self.source)
        self.assertEqual(self.source.read_bytes(), before)

    def test_load_restores_cpu_rng_and_preserves_deserialization_allowlist(self):
        path = save_policy(self.policy(), self.root / "rng_roundtrip.pt")
        before, globals_before = torch.get_rng_state().clone(), set(torch.serialization.get_safe_globals())
        load_policy(path)
        torch.testing.assert_close(torch.get_rng_state(), before, rtol=0, atol=0)
        self.assertEqual(set(torch.serialization.get_safe_globals()), globals_before)

    def test_tampered_formats_versions_shapes_and_weights_are_rejected(self):
        path = save_policy(self.policy(), self.root / "tamper_original.pt")
        changes = (lambda d: d.update(format_version="future"),
                   lambda d: d["metadata"].update(reward_version="future"),
                   lambda d: d["metadata"].update(init_mode="bad"),
                   lambda d: d["actor_state_dict"].update({"unexpected": torch.zeros(1)}),
                   lambda d: d["actor_state_dict"]["edge_mlp.2.bias"].add_(1),
                   lambda d: d["actor_state_dict"]["edge_mlp.2.bias"].fill_(float("nan")))
        for index, change in enumerate(changes):
            payload = torch.load(path, weights_only=True)
            change(payload)
            altered = self.root / f"tampered_{index}.pt"
            torch.save(payload, altered)
            with self.subTest(index=index), self.assertRaises(ValueError):
                load_policy(altered)

    def test_unsupported_serialized_objects_are_rejected_without_allowlist_changes(self):
        path = save_policy(self.policy(), self.root / "unsafe_metadata.pt")
        payload = torch.load(path, weights_only=True)
        payload["unexpected_datetime"] = datetime.now()
        torch.save(payload, path)
        before = set(torch.serialization.get_safe_globals())
        with self.assertRaisesRegex(ValueError, "unsupported"):
            load_policy(path)
        self.assertEqual(set(torch.serialization.get_safe_globals()), before)

    def test_nonfinite_provenance_is_rejected_before_writing(self):
        path = self.root / "invalid_provenance.pt"
        with self.assertRaises(ValueError):
            save_policy(self.policy(), path, provenance={"bad": float("nan")})
        self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
