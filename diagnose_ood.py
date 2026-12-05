import argparse
import csv
import json
import sys
from pathlib import Path

import gymnasium
import jax
import mujoco
import numpy as np
import ogbench  # Registers the MuJoCo maze environments.
from scipy.spatial import cKDTree

from run import ENV_NAME, IMPLS, PILOT_DEPTHS
from scaling_crl import ScalingCRLAgent


def validation_pairs(dataset, rng, count, goal_offset):
    observations = dataset['observations']
    terminals = np.flatnonzero(dataset['terminals'])
    starts = np.arange(len(observations) - goal_offset)
    goals = starts + goal_offset
    ends = terminals[np.searchsorted(terminals, starts)]
    distance = np.linalg.norm(observations[starts, :2] - observations[goals, :2], axis=1)
    valid = starts[(goals <= ends) & (distance >= 1.0) & (distance <= 6.0)]
    if valid.size < count:
        raise ValueError(f'Only {valid.size} validation states meet the diagnostic goal criteria')
    chosen = rng.choice(valid, size=count, replace=False)
    return chosen, chosen + goal_offset


def action_support(neighbors, proposal):
    """Compare a policy action with observed actions near the state."""
    pairwise = np.linalg.norm(neighbors[:, None] - neighbors[None, :], axis=-1)
    np.fill_diagonal(pairwise, np.inf)
    reference = np.partition(pairwise, 4, axis=1)[:, :5].mean(axis=1)
    distances = np.linalg.norm(neighbors - proposal, axis=1)
    score = float(np.partition(distances, 4)[:5].mean())
    threshold = float(np.quantile(reference, 0.9))
    return neighbors[reference.argmin()], score, threshold, score > threshold


def state_neighbors(training, states, rng):
    indices = np.flatnonzero(~training['terminals'].astype(bool))
    subset = rng.choice(indices, size=min(100_000, len(indices)), replace=False)
    observations = training['observations'][subset].astype(np.float64)
    mean, scale = observations.mean(axis=0), observations.std(axis=0).clip(1e-6)
    tree = cKDTree((observations - mean) / scale)
    distances, indices = tree.query((states - mean) / scale, k=32)
    return training['actions'][subset[indices]], distances[:, -1]


def restore_pilot_agent(results, depth, step, observations, actions):
    from utils.flax_utils import restore_agent

    files = list((results / f'k1-d{depth}').glob(f'*/*/*/params_{step}.pkl'))
    if len(files) != 1:
        raise ValueError(f'Expected exactly one checkpoint for depth {depth}, step {step} in {results}')
    flags = json.loads((files[0].parent / 'flags.json').read_text())
    config = flags['agent']
    if (flags['env_name'], flags['seed'], config['agent_name'], config['depth']) != (ENV_NAME, 0, 'scaling_crl', depth):
        raise ValueError(f'Unexpected pilot config for {files[0]}')
    agent = ScalingCRLAgent.create(0, observations, actions, config)
    return restore_agent(agent, str(files[0].parent), step)


def rollout(env, qpos, qvel, goal, first_action, continuation, keys):
    mujoco.mj_resetData(env.model, env.data)
    env.set_goal(goal_xy=goal[:2])
    env.set_state(qpos, qvel)
    action = first_action
    for index, key in enumerate(keys):
        observation, _, terminated, truncated, info = env.step(action)
        if info['success'] or terminated or truncated or index == len(keys) - 1:
            return int(info['success'])
        action = np.asarray(continuation.sample_actions(observation.astype(np.float32), goal, key, temperature=1.0))


def measure(env, agent, continuation, validation, starts, goals, neighbors, state_distances, args, step, depth):
    observations = validation['observations'][starts].astype(np.float32)
    goal_observations = validation['observations'][goals].astype(np.float32)
    proposals = np.asarray(agent.sample_actions(observations, goal_observations, jax.random.PRNGKey(0)))
    support = [action_support(candidate_actions, action) for candidate_actions, action in zip(neighbors, proposals)]
    behavior_actions = np.stack([item[0] for item in support])
    critic = agent.critic
    phi, psi = critic.apply_fn(
        critic.params, np.tile(observations, (2, 1)), np.concatenate((proposals, behavior_actions)),
        np.tile(goal_observations, (2, 1)),
    )
    policy_q, behavior_q = np.split(-np.linalg.norm(np.asarray(phi - psi), axis=1), 2)

    rows = []
    for index, start in enumerate(starts):
        goal = goal_observations[index]
        qpos, qvel = validation['qpos'][start], validation['qvel'][start]
        policy_successes, behavior_successes = [], []
        for repeat in range(args.repeats):
            rng = np.random.default_rng([args.seed, int(start), repeat])
            keys = rng.integers(0, 2**32, size=(args.horizon, 2), dtype=np.uint32)
            policy_successes.append(rollout(env, qpos, qvel, goal, proposals[index], continuation, keys))
            behavior_successes.append(rollout(env, qpos, qvel, goal, behavior_actions[index], continuation, keys))
        _, action_distance, threshold, low_support = support[index]
        policy_rate = sum(policy_successes) / args.repeats
        behavior_rate = sum(behavior_successes) / args.repeats
        rows.append(dict(
            step=step, depth=depth, state_index=int(start), goal_index=int(goals[index]),
            neighbor_state_distance=float(state_distances[index]), policy_action_distance=action_distance,
            support_threshold=threshold, low_support=low_support, policy_q=float(policy_q[index]),
            behavior_q=float(behavior_q[index]), policy_success=policy_rate, behavior_success=behavior_rate,
            ranking_reversal=bool(low_support and policy_q[index] > behavior_q[index] and policy_rate < behavior_rate),
        ))
    return rows


def main():
    parser = argparse.ArgumentParser(description='Pair policy and data-supported actions at the same validation states.')
    parser.add_argument('results', type=Path)
    parser.add_argument('--dataset-dir', type=Path, required=True)
    parser.add_argument('--steps', type=int, nargs='+', default=[150_000, 200_000])
    parser.add_argument('--states', type=int, default=64)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--horizon', type=int, default=100)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    if min(args.states, args.repeats, args.horizon, *args.steps) <= 0 or args.seed < 0:
        parser.error('steps, states, repeats and horizon must be positive, and seed must be nonnegative')
    if not (IMPLS / 'main.py').is_file():
        parser.error('prepare OGBench first with bash scripts/prepare.sh')
    sys.path.insert(0, str(IMPLS))
    rng = np.random.default_rng(args.seed)
    with np.load(args.dataset_dir / f'{ENV_NAME}-val.npz') as archive:
        validation = {key: archive[key] for key in ('observations', 'actions', 'terminals', 'qpos', 'qvel')}
    starts, goals = validation_pairs(validation, rng, args.states, goal_offset=20)
    with np.load(args.dataset_dir / f'{ENV_NAME}.npz') as archive:
        neighbors, distances = state_neighbors(archive, validation['observations'][starts], rng)

    rows, summary = [], []
    with gymnasium.make('antmaze-giant-v0', render_mode=None) as env:
        for step in args.steps:
            agents = {d: restore_pilot_agent(args.results, d, step, validation['observations'][:1],
                                             validation['actions'][:1]) for d in PILOT_DEPTHS}
            for depth, agent in agents.items():
                compared = measure(env.unwrapped, agent, agents[4], validation, starts, goals, neighbors,
                                   distances, args, step, depth)
                rows.extend(compared)
                low = sum(r['low_support'] for r in compared)
                reversals = sum(r['ranking_reversal'] for r in compared)
                summary.append(dict(step=step, depth=depth, states=len(compared), low_support=low,
                                    ranking_reversals=reversals, reversal_rate=reversals / low if low else None))
                print(f'{step:,} updates, depth {depth}: {reversals}/{low} low-support states had a ranking reversal',
                      flush=True)

    with (args.results / 'ood_pairs.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (args.results / 'ood_summary.json').write_text(json.dumps(dict(
        seed=args.seed, repeats=args.repeats, horizon=args.horizon, continuation_depth=4, results=summary,
    ), indent=2) + '\n')


if __name__ == '__main__':
    main()
