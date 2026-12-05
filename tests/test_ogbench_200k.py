import subprocess
import sys
import unittest
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from agents.crl import CRLAgent, get_config
from flax.traverse_util import flatten_dict

from run import ROOT, ogbench_training_command


class OGBenchShortRunTest(unittest.TestCase):
    def test_baseline_keeps_the_published_crl_architecture_and_task_hyperparameters(self):
        command = ogbench_training_command(0, Path('/tmp/results'), smoke=False)
        self.assertIn('--agent=agents/crl.py', command)
        self.assertIn('--agent.alpha=0.1', command)
        self.assertIn('--agent.discount=0.995', command)
        self.assertIn('--eval_episodes=50', command)
        self.assertIn('--train_steps=200000', command)
        self.assertIn('--save_interval=200000', command)
        self.assertFalse(any(arg.startswith('--agent.residual_depth') for arg in command))
        self.assertFalse(any('hidden_dims' in arg for arg in command))
        config = get_config()
        self.assertEqual(config.actor_hidden_dims, (512, 512, 512))
        self.assertEqual(config.value_hidden_dims, (512, 512, 512))
        self.assertEqual(config.batch_size, 1024)
        self.assertEqual(config.actor_loss, 'ddpgbc')
        self.assertEqual(config.residual_depth, 0)

    def test_default_ogbench_plan_only_launches_the_original_baseline(self):
        plan = subprocess.check_output([sys.executable, str(ROOT / 'run.py'), '--ogbench', '--plan', '--gpus', '0'],
                                       text=True).splitlines()
        self.assertEqual(len(plan), 1)
        self.assertTrue(plan[0].startswith('k2-d0 '))
        self.assertNotIn('--agent.residual_depth', plan[0])

    def test_residual_flag_leaves_all_original_weights_equal_at_initialization(self):
        rng = np.random.default_rng(2)
        observations = jnp.asarray(rng.standard_normal((4, 29)), dtype=jnp.float32)
        actions = jnp.zeros((4, 8))
        config = get_config()
        config.actor_hidden_dims = config.value_hidden_dims = (8, 8, 8)
        config.latent_dim = 4
        baseline = CRLAgent.create(0, observations, actions, config)
        original_weights = flatten_dict(baseline.network.params)
        for depth in (4, 16, 64):
            with self.subTest(depth=depth):
                config.residual_depth = depth
                agent = CRLAgent.create(0, observations, actions, config)
                weights = flatten_dict(agent.network.params)
                for name, value in original_weights.items():
                    np.testing.assert_array_equal(weights[name], value)
                for tower in ('actor_net', 'phi', 'psi'):
                    kernels = [key for key in weights if tower in key and 'scaling_residual' in key and key[-1] == 'kernel']
                    self.assertEqual(len(kernels), depth)
                    if tower != 'actor_net':
                        self.assertTrue(all(weights[key].shape[0] == 2 for key in kernels))
                q, _, _ = agent.network.select('critic')(observations, observations, actions, info=True)
                self.assertEqual(q.shape, (2, 4))
        config.residual_depth = 4
        agent = CRLAgent.create(0, observations, actions, config)
        batch = dict(observations=observations, actions=actions, value_goals=jnp.roll(observations, 1, axis=0),
                     actor_goals=jnp.roll(observations, 1, axis=0))
        updated, metrics = agent.update(batch)
        self.assertEqual(int(updated.network.step), int(agent.network.step) + 1)
        self.assertTrue(all(np.isfinite(v) for v in jax.device_get(metrics).values()))
