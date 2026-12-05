import shlex
import subprocess
import sys
import unittest

import jax
import numpy as np
from agents.crl import CRLAgent, get_config

from ogbench_parallel import DataParallelCRL
from run import ROOT


class OGBenchMultiGpuTest(unittest.TestCase):
    def test_plan_assigns_distinct_gpu_groups_to_single_jobs(self):
        plan = subprocess.check_output([
            sys.executable, str(ROOT / 'run.py'), '--ogbench', '--depths', '16', '64',
            '--gpus', '0,1,2,3', '--devices-per-job', '2', '--benchmark-updates', '2000', '--plan',
        ], text=True).splitlines()
        self.assertEqual(len(plan), 2)
        self.assertIn('CUDA_VISIBLE_DEVICES=0,1', shlex.split(plan[0]))
        self.assertIn('CUDA_VISIBLE_DEVICES=2,3', shlex.split(plan[1]))
        for line in plan:
            command = shlex.split(line)
            self.assertIn('--data_parallel_devices=2', command)
            self.assertIn('--benchmark_updates=2000', command)
            self.assertNotIn('--agent.batch_size=', line)

    def test_global_loss_optimizer_and_serializable_replica_match_one_device(self):
        devices = jax.local_devices(backend='cpu')
        if len(devices) < 4:
            self.skipTest('Set XLA_FLAGS=--xla_force_host_platform_device_count=8 to run sharding parity.')
        rng = np.random.default_rng(4)
        observations = rng.normal(size=(8, 29)).astype(np.float32)
        actions = rng.uniform(-1, 1, (8, 8)).astype(np.float32)
        batch = dict(observations=observations, actions=actions,
                     actor_goals=np.roll(observations, 3, axis=0), value_goals=np.roll(observations, 1, axis=0))
        config = get_config()
        config.actor_hidden_dims = config.value_hidden_dims = (8, 8, 8)
        config.latent_dim = 4
        config.residual_depth = 4
        config.batch_size = 8
        agent = CRLAgent.create(0, observations, actions, config)
        expected, expected_metrics = agent.update(batch)
        _, expected_validation = expected.total_loss(batch, grad_params=None)
        for count in (n for n in (2, 4, 8) if n <= len(devices)):
            with self.subTest(devices=count):
                parallel = DataParallelCRL(devices[:count], 8)
                distributed = parallel.place_agent(CRLAgent.create(0, observations, actions, config))
                placed_batch = jax.device_put(batch, parallel.batch_sharding)
                self.assertEqual(len(placed_batch['observations'].addressable_shards), count)
                self.assertEqual(placed_batch['observations'].addressable_shards[0].data.shape, (8 // count, 29))
                actual, metrics = parallel.update(distributed, batch)
                self.assertTrue(actual.rng.sharding.is_fully_replicated)
                replica = parallel.on_device(actual, devices[0])
                for reference, sharded in zip(jax.tree.leaves(expected), jax.tree.leaves(replica)):
                    np.testing.assert_allclose(reference, sharded, rtol=3e-4, atol=2e-6)
                for name in expected_metrics:
                    np.testing.assert_allclose(expected_metrics[name], metrics[name], rtol=1e-4, atol=2e-6)
                validation = parallel.validation(actual, batch)
                for name in expected_validation:
                    np.testing.assert_allclose(expected_validation[name], validation[name], rtol=1e-4, atol=2e-6)
        with self.assertRaisesRegex(ValueError, 'divisible'):
            DataParallelCRL(devices[:4], 6)
