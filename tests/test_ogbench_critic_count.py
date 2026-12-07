import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from agents.crl import CRLAgent, get_config
from flax.traverse_util import flatten_dict

from plot_results import critic_comparison_rows, load_critic_reference
from run import ROOT


class OGBenchCriticCountTest(unittest.TestCase):
    def test_plan_selects_five_critics_at_the_three_residual_depths(self):
        plan = subprocess.check_output([
            sys.executable, str(ROOT / 'run.py'), '--ogbench', '--critics', '5',
            '--gpus', '0,1,2', '--plan',
        ], text=True).splitlines()
        self.assertEqual(len(plan), 3)
        for line, depth in zip(plan, (4, 16, 64)):
            command = shlex.split(line)
            self.assertEqual(command[0], f'k5-d{depth}')
            for flag in ('--agent.num_critics=5', f'--agent.residual_depth={depth}', '--train_steps=200000',
                         '--agent.alpha=0.1', '--agent.discount=0.995', '--eval_episodes=50'):
                self.assertIn(flag, command)

    def test_five_independent_critics_and_actor_minimum(self):
        config = get_config()
        config.actor_hidden_dims = config.value_hidden_dims = (8, 8, 8)
        config.latent_dim = 4
        config.num_critics = 5
        rng = np.random.default_rng(0)
        states = jnp.asarray(rng.standard_normal((8, 29)), dtype=jnp.float32)
        goals = jnp.roll(states, 1, axis=0)
        actions = jnp.zeros((8, 8))
        batch = dict(observations=states, actions=actions, actor_goals=goals, value_goals=goals)
        for depth in (4, 16, 64):
            with self.subTest(depth=depth):
                config.residual_depth = depth
                agent = CRLAgent.create(0, states, actions, config)
                kernel = next(value for path, value in flatten_dict(agent.network.params).items()
                              if 'phi' in path and 'scaling_residual' in path and path[-1] == 'kernel')
                self.assertEqual(kernel.shape[0], 5)
                self.assertEqual(len({part.tobytes() for part in np.asarray(kernel)}), 5)
                actor_actions = agent.network.select('actor')(states, goals).mode().clip(-1, 1)
                qs = agent.network.select('critic')(states, goals, actor_actions)
                self.assertEqual(qs.shape, (5, 8))
                _, metrics = agent.actor_loss(batch, agent.network.params)
                np.testing.assert_allclose(metrics['q_mean'], qs.min(axis=0).mean(), rtol=1e-6)
        config.residual_depth = 4
        agent = CRLAgent.create(0, states, actions, config)
        updated, info = agent.update(batch)
        self.assertEqual(int(updated.network.step), int(agent.network.step) + 1)
        self.assertTrue(all(np.isfinite(x) for x in jax.device_get(info).values()))

    def test_comparison_reports_percent_point_gains_and_change_in_depth_gap(self):
        with tempfile.TemporaryDirectory() as folder:
            reference = Path(folder) / 'reference.csv'
            reference.write_text('depth,step,success\n4,100000,0.25\n16,100000,0.05\n')
            curves = load_critic_reference(reference, (4, 16), (100_000,))
        curves.update({(5, 4): ([100_000], [0.3]), (5, 16): ([100_000], [0.22])})
        rows = critic_comparison_rows(curves, (4, 16), (100_000,))
        self.assertAlmostEqual(rows[1]['k5_minus_k2_pp'], 17.0)
        self.assertAlmostEqual(rows[1]['depth_gap_shrinkage_pp'], 12.0)
