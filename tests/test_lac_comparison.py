import csv
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from lac_experiment import combine_results, condition_observations, evaluate, make_config, sample_tasks


class LACComparisonTest(unittest.TestCase):
    def test_author_settings_and_explicit_depth(self):
        for depth in (4, 64):
            config = make_config(dict(v_max=0.0), depth)
            self.assertEqual(config['critic_num_layers'], depth)
            self.assertEqual(config['horizon_length'], 4)
            self.assertEqual(config['discount'], 0.995)
            self.assertEqual(config['lmbda'], 10.0)
            self.assertAlmostEqual(config['v_min'], -200)

    def test_hybrid_keeps_goal_fixed_through_bootstrap(self):
        goals = np.arange(15, dtype=np.float32).reshape(5, 3)
        np.random.seed(0)

        def sample(task):
            def sample_batch(size):
                return dict(observations=np.zeros((size, 3), np.float32),
                            next_observations=np.zeros((size, 4, 3), np.float32),
                            rewards=np.full((size, 4), task, np.float32))
            return sample_batch

        batch = sample_tasks([sample(task) for task in range(5)], goals, 256)
        task = batch['rewards'][:, 0].astype(int)
        self.assertEqual(set(task), set(range(5)))
        np.testing.assert_array_equal(batch['observations'][:, 3:], goals[task])
        np.testing.assert_array_equal(batch['next_observations'][:, :, 3:],
                                      np.repeat(goals[task, None], 4, axis=1))
        np.testing.assert_array_equal(condition_observations(np.ones(3), goals[1])[3:], goals[1])

    def test_evaluation_seeds_global_maze_noise_without_advancing_training_rng(self):
        starts = []

        def reset(seed):
            starts.append(np.random.uniform())
            return np.zeros(3), {}

        agent = SimpleNamespace(sample_actions=lambda observations: np.zeros(1))
        env = SimpleNamespace(action_space=SimpleNamespace(seed=lambda seed: None), reset=reset,
                              step=lambda action: (None, 0, True, False, {'success': 1}))
        np.random.seed(123)
        expected = np.random.uniform()
        np.random.seed(123)
        self.assertEqual(evaluate(agent, env, task=1, episodes=2, goal=None), 2)
        self.assertEqual(evaluate(agent, env, task=1, episodes=2, goal=None), 2)
        self.assertEqual(starts[:2], starts[2:])
        self.assertEqual(np.random.uniform(), expected)

    def test_compare_needs_all_five_goals_and_reports_percentage_point_gap(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / 'reference.csv'
            reference.write_text('depth,step,success\n4,100000,.264\n4,200000,.356\n64,100000,.004\n64,200000,0\n')
            for method in ('lac', 'scale-lac'):
                for depth in (4, 64):
                    for task in range(1, 6):
                        name = f'task{task}' if method == 'lac' else 'shared'
                        prefix = 'scale-lac-critic' if method == 'scale-lac' else method
                        folder = root / f'{prefix}-d{depth}' / name
                        folder.mkdir(parents=True, exist_ok=True)
                        with (folder / 'eval.csv').open('a') as stream:
                            if stream.tell() == 0:
                                stream.write('step,task,success,successes,episodes\n')
                            for step in (100000, 200000):
                                stream.write(f'{step},{task},{task/10}, {task * 5},50\n')
            out = combine_results(root, reference)
            with out.open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 6)
            self.assertEqual(float(rows[1]['depth64_minus_depth4_pp']), -35.6)
            self.assertAlmostEqual(float(rows[3]['depth64_success']), .3)
            (root / 'lac-d4' / 'task5' / 'eval.csv').unlink()
            with self.assertRaises(FileNotFoundError):
                combine_results(root, reference)
