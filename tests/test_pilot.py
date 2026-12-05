import unittest

import numpy as np

from diagnose_ood import action_support, validation_pairs
from run import training_command


class PilotTest(unittest.TestCase):
    def test_only_pilot_shortens_the_run_and_pairs_evaluation(self):
        command = training_command(1, 64, '/tmp/results', smoke=False, pilot=True)
        self.assertIn('--train_steps=200000', command)
        self.assertIn('--eval_interval=50000', command)
        self.assertIn('--save_interval=50000', command)
        self.assertIn('--early_eval_episodes=20', command)
        self.assertIn('--early_eval_steps=100000', command)
        self.assertIn('--eval_episodes=50', command)
        self.assertIn('--paired_eval_seed=0', command)
        self.assertNotIn('--train_steps=200000', training_command(1, 64, '/tmp/results', smoke=False))

    def test_action_support_reference_is_a_real_neighbor_action(self):
        neighbors = np.arange(32)[:, None] * np.ones((1, 8)) / 1000
        center, _, _, low_support = action_support(neighbors, np.ones(8))
        self.assertTrue(np.any(np.all(neighbors == center, axis=1)))
        self.assertTrue(low_support)
        self.assertFalse(action_support(neighbors, center)[3])

    def test_validation_pairs_never_cross_into_the_next_trajectory(self):
        obs = np.zeros((10, 29))
        obs[:, 0] = [0, 1, 2, 3, 4, 10, 11, 12, 13, 14]
        data = {'observations': obs, 'terminals': np.array([0, 0, 0, 0, 1, 0, 0, 0, 0, 1])}
        starts, goals = validation_pairs(data, np.random.default_rng(0), count=6, goal_offset=2)
        np.testing.assert_array_equal(goals - starts, 2)
        np.testing.assert_array_equal(starts // 5, goals // 5)
        self.assertEqual(len(starts), 6)
