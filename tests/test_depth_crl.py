import unittest

import jax
import jax.numpy as jnp
import numpy as np
from agents.crl import CRLAgent, get_config as ogbench_config
from flax.traverse_util import flatten_dict
from utils.datasets import Dataset

from run import DEPTHS, training_command
from scaling_crl import ScalingCRLAgent, ScalingGCDataset, get_config as scaling_config


class DepthCRLTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.obs = jnp.asarray(rng.standard_normal((4, 29)), dtype=jnp.float32)
        self.goals = jnp.roll(self.obs, 1, axis=0)
        self.actions = jnp.zeros((4, 8))
        self.batch = dict(observations=self.obs, actions=self.actions, value_goals=self.goals, actor_goals=self.goals)

    def test_scaling_residual_depth_applies_to_all_three_backbones(self):
        for depth in DEPTHS:
            with self.subTest(depth=depth):
                config = scaling_config()
                config.depth, config.width, config.latent_dim = depth, 8, 4
                agent = ScalingCRLAgent.create(0, self.obs, self.actions, config)
                critic_params = agent.critic.params['params']
                for params in (agent.actor.params['params'], critic_params['phi'], critic_params['psi']):
                    kernels = [path for path in flatten_dict(params)
                               if any(key.startswith('block_') for key in path) and path[-1] == 'kernel']
                    self.assertEqual(len(kernels), depth)

    def test_scaling_actor_loss_is_independent_of_dataset_actions(self):
        config = scaling_config()
        config.width, config.latent_dim = 8, 4
        agent = ScalingCRLAgent.create(0, self.obs, self.actions, config)
        _, info = agent.total_loss(self.batch, grad_params=None)
        _, changed = agent.total_loss(dict(self.batch, actions=jnp.ones_like(self.actions)), grad_params=None)
        self.assertEqual(info['actor/actor_loss'], changed['actor/actor_loss'])
        self.assertNotEqual(info['critic/contrastive_loss'], changed['critic/contrastive_loss'])
        updated, info = agent.update(self.batch)
        self.assertEqual(int(updated.actor.step), 1)
        self.assertEqual(int(updated.critic.step), 1)
        self.assertEqual(int(updated.entropy.step), 1)
        self.assertTrue(all(np.isfinite(value) for value in jax.device_get(info).values()))

    def test_scaling_goals_stay_within_the_sampled_trajectory(self):
        dataset = Dataset.create(observations=np.arange(5)[:, None], actions=np.zeros((5, 1)),
                                 terminals=np.array([0, 1, 0, 0, 1]))
        sampler = ScalingGCDataset(dataset, scaling_config())
        starts = np.tile([0, 2, 4], 100)
        batch = sampler.sample(len(starts), idxs=starts)
        np.testing.assert_array_equal(batch['actor_goals'], batch['value_goals'])
        goals = batch['actor_goals'][:, 0]
        self.assertTrue(np.all(goals >= starts))
        self.assertTrue(np.all(goals <= np.where(starts == 0, 1, 4)))
        self.assertTrue(np.all(goals[starts == 4] == 4))

    def test_ogbench_uses_minimum_of_two_critics_with_bc(self):
        config = ogbench_config()
        config.actor_hidden_dims = config.value_hidden_dims = (8,) * 4
        config.latent_dim = 4
        agent = CRLAgent.create(0, self.obs, self.actions, config)
        mode = agent.network.select('actor')(self.obs, self.goals).mode().clip(-1, 1)
        q, _, _ = agent.network.select('critic')(self.obs, self.goals, mode, info=True)
        self.assertEqual(q.shape, (2, len(self.obs)))
        _, info = agent.actor_loss(self.batch, agent.network.params, jax.random.PRNGKey(0))
        np.testing.assert_allclose(info['q_mean'], q.min(axis=0).mean(), rtol=1e-6)
        self.assertIn('bc_loss', info)

    def test_launcher_selects_the_two_offline_configurations(self):
        single = training_command(1, 64, '/tmp/results', smoke=False)
        double = training_command(2, 64, '/tmp/results', smoke=False)
        self.assertTrue(any(arg.endswith('/scaling_crl.py') for arg in single))
        self.assertIn('--agent.depth=64', single)
        self.assertFalse(any(arg.startswith('--agent.alpha=') for arg in single))
        self.assertIn('--agent=agents/crl.py', double)
        self.assertIn('--agent.alpha=0.1', double)
        self.assertIn('--agent.discount=0.995', double)
        self.assertIn(f'--agent.actor_hidden_dims={(512,) * 64}', double)


if __name__ == '__main__':
    unittest.main()
