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

from run import ENV_NAME, IMPLS, OGBENCH_CRITICS, OGBENCH_IMPLS, OGBENCH_RESIDUAL_DEPTHS, PILOT_DEPTHS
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


def checkpoint_path(results, critics, depth, step):
    files = list((results / f'k{critics}-d{depth}').glob(f'*/*/*/params_{step}.pkl'))
    if len(files) != 1:
        raise ValueError(f'Expected exactly one checkpoint for K={critics}, depth {depth}, step {step} in {results}')
    return files[0]


def restore_pilot_agent(results, depth, step, observations, actions):
    from utils.flax_utils import restore_agent

    path = checkpoint_path(results, 1, depth, step)
    flags = json.loads((path.parent / 'flags.json').read_text())
    config = flags['agent']
    if (flags['env_name'], flags['seed'], config['agent_name'], config['depth']) != (ENV_NAME, 0, 'scaling_crl', depth):
        raise ValueError(f'Unexpected pilot config for {path}')
    agent = ScalingCRLAgent.create(0, observations, actions, config)
    return restore_agent(agent, str(path.parent), step)


def restore_ogbench_agent(path, critics, depth, step, observations, actions):
    from agents.crl import CRLAgent
    from utils.flax_utils import restore_agent

    flags = json.loads((path.parent / 'flags.json').read_text())
    config = flags['agent']
    actual = (flags['env_name'], flags['seed'], config['agent_name'], config['actor_loss'],
              config.get('num_critics', 2), config['residual_depth'])
    if actual != (ENV_NAME, 0, 'crl', 'ddpgbc', critics, depth):
        raise ValueError(f'Unexpected OGBench critic-count config for {path}')
    config['actor_hidden_dims'] = tuple(config['actor_hidden_dims'])
    config['value_hidden_dims'] = tuple(config['value_hidden_dims'])
    agent = CRLAgent.create(0, observations, actions, config)
    agent = restore_agent(agent, str(path.parent), step)
    return agent.replace(network=agent.network.replace(opt_state=None))


def rollout(env, qpos, qvel, goal, first_action, continuation, keys, temperature=1.0):
    mujoco.mj_resetData(env.model, env.data)
    env.set_goal(goal_xy=goal[:2])
    env.set_state(qpos, qvel)
    action = first_action
    for index, key in enumerate(keys):
        observation, _, terminated, truncated, info = env.step(action)
        if info['success'] or terminated or truncated or index == len(keys) - 1:
            return int(info['success'])
        action = np.asarray(continuation.sample_actions(observation.astype(np.float32), goal, key,
                                                        temperature=temperature))


def action_outcomes(env, proposer, continuation, validation, starts, goals, neighbors, state_distances, args,
                    continuation_temperature=1.0):
    observations = validation['observations'][starts].astype(np.float32)
    goal_observations = validation['observations'][goals].astype(np.float32)
    proposals = np.asarray(proposer.sample_actions(observations, goal_observations, jax.random.PRNGKey(0),
                                                   temperature=0.0))
    support = [action_support(candidate_actions, action) for candidate_actions, action in zip(neighbors, proposals)]
    behavior_actions = np.stack([item[0] for item in support])
    inputs = (np.tile(observations, (2, 1)), np.tile(goal_observations, (2, 1)),
              np.concatenate((proposals, behavior_actions)))

    rows = []
    for index, start in enumerate(starts):
        goal = goal_observations[index]
        qpos, qvel = validation['qpos'][start], validation['qvel'][start]
        policy_successes, behavior_successes = [], []
        for repeat in range(args.repeats):
            rng = np.random.default_rng([args.seed, int(start), repeat])
            keys = rng.integers(0, 2**32, size=(args.horizon, 2), dtype=np.uint32)
            policy_successes.append(rollout(env, qpos, qvel, goal, proposals[index], continuation, keys,
                                            continuation_temperature))
            behavior_successes.append(rollout(env, qpos, qvel, goal, behavior_actions[index], continuation, keys,
                                              continuation_temperature))
        _, action_distance, threshold, low_support = support[index]
        policy_rate = sum(policy_successes) / args.repeats
        behavior_rate = sum(behavior_successes) / args.repeats
        rows.append(dict(
            state_index=int(start), goal_index=int(goals[index]),
            neighbor_state_distance=float(state_distances[index]), policy_action_distance=action_distance,
            support_threshold=threshold, low_support=low_support, policy_success=policy_rate, behavior_success=behavior_rate,
        ))
    return inputs, rows


def score_outcomes(outcomes, scores, step, depth):
    scores = np.asarray(scores)
    if scores.shape != (2 * len(outcomes),) or not np.isfinite(scores).all():
        raise ValueError('Expected two finite critic scores per validation state')
    policy_q, behavior_q = np.split(scores, 2)
    return [dict(step=step, depth=depth, **row, policy_q=float(pq), behavior_q=float(bq),
                 ranking_reversal=bool(row['low_support'] and pq > bq and row['policy_success'] < row['behavior_success']))
            for row, pq, bq in zip(outcomes, policy_q, behavior_q)]


def measure(env, agent, continuation, validation, starts, goals, neighbors, state_distances, args, step, depth):
    (observations, goal_observations, actions), outcomes = action_outcomes(
        env, agent, continuation, validation, starts, goals, neighbors, state_distances, args
    )
    critic = agent.critic
    phi, psi = critic.apply_fn(critic.params, observations, actions, goal_observations)
    return score_outcomes(outcomes, -np.linalg.norm(np.asarray(phi - psi), axis=1), step, depth)


def summarize_pairs(rows, step, depth):
    low = sum(row['low_support'] for row in rows)
    reversals = sum(row['ranking_reversal'] for row in rows)
    return dict(step=step, depth=depth, states=len(rows), low_support=low,
                ranking_reversals=reversals, reversal_rate=reversals / low if low else None)


def main():
    parser = argparse.ArgumentParser(description='Pair policy and data-supported actions at the same validation states.')
    parser.add_argument('results', type=Path)
    parser.add_argument('--dataset-dir', type=Path, required=True)
    parser.add_argument('--steps', type=int, nargs='+')
    parser.add_argument('--ogbench', action='store_true', help='Compare K=2 and K=5 OGBench CRL checkpoints.')
    parser.add_argument('--reference-results', type=Path, help='Directory containing the earlier K=2 jobs.')
    parser.add_argument('--depths', type=int, nargs='+', choices=OGBENCH_RESIDUAL_DEPTHS)
    parser.add_argument('--states', type=int, default=64)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--horizon', type=int, default=100)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    if not args.ogbench and (args.reference_results or args.depths):
        parser.error('--reference-results and --depths require --ogbench')
    steps = args.steps or ([200_000] if args.ogbench else [150_000, 200_000])
    depths = (args.depths or OGBENCH_RESIDUAL_DEPTHS) if args.ogbench else PILOT_DEPTHS
    if min(args.states, args.repeats, args.horizon, *steps) <= 0 or args.seed < 0:
        parser.error('steps, states, repeats and horizon must be positive, and seed must be nonnegative')
    if len(steps) != len(set(steps)) or len(depths) != len(set(depths)):
        parser.error('steps and depths must not contain duplicates')
    impls = OGBENCH_IMPLS if args.ogbench else IMPLS
    if not (impls / 'main.py').is_file():
        setup = 'bash scripts/prepare.sh --ogbench' if args.ogbench else 'bash scripts/prepare.sh'
        parser.error(f'prepare OGBench first with {setup}')
    sys.path.insert(0, str(impls))
    if args.ogbench:
        reference = args.reference_results or args.results
        try:
            checkpoints = {(k, d, step): checkpoint_path(reference if k == 2 else args.results, k, d, step)
                           for k in OGBENCH_CRITICS for d in depths for step in steps}
            for step in steps:
                if (2, 4, step) not in checkpoints:
                    checkpoints[2, 4, step] = checkpoint_path(reference, 2, 4, step)
        except ValueError as exc:
            parser.error(str(exc))
    rng = np.random.default_rng(args.seed)
    with np.load(args.dataset_dir / f'{ENV_NAME}-val.npz') as archive:
        validation = {key: archive[key] for key in ('observations', 'actions', 'terminals', 'qpos', 'qvel')}
    starts, goals = validation_pairs(validation, rng, args.states, goal_offset=20)
    with np.load(args.dataset_dir / f'{ENV_NAME}.npz') as archive:
        neighbors, distances = state_neighbors(archive, validation['observations'][starts], rng)

    rows, summary = [], []
    observations, actions = validation['observations'][:1], validation['actions'][:1]
    with gymnasium.make('antmaze-giant-v0', render_mode=None) as env:
        for step in steps:
            if args.ogbench:
                continuation = restore_ogbench_agent(checkpoints[2, 4, step], 2, 4, step, observations, actions)
                for depth in depths:
                    k2 = continuation if depth == 4 else restore_ogbench_agent(
                        checkpoints[2, depth, step], 2, depth, step, observations, actions
                    )
                    inputs, outcomes = action_outcomes(env.unwrapped, k2, continuation, validation, starts, goals,
                                                       neighbors, distances, args, continuation_temperature=0.3)
                    for k in OGBENCH_CRITICS:
                        agent = k2 if k == 2 else restore_ogbench_agent(
                            checkpoints[k, depth, step], k, depth, step, observations, actions
                        )
                        scores = np.asarray(agent.network.select('critic')(*inputs)).min(axis=0)
                        compared = score_outcomes(outcomes, scores, step, depth)
                        rows.extend(dict(critics=k, **row) for row in compared)
                        summary.append(dict(critics=k, **summarize_pairs(compared, step, depth)))
            else:
                agents = {d: restore_pilot_agent(args.results, d, step, observations, actions) for d in depths}
                for depth, agent in agents.items():
                    compared = measure(env.unwrapped, agent, agents[4], validation, starts, goals, neighbors,
                                       distances, args, step, depth)
                    rows.extend(compared)
                    summary.append(summarize_pairs(compared, step, depth))

    prefix = 'critic_ood' if args.ogbench else 'ood'
    with (args.results / f'{prefix}_pairs.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    report = dict(seed=args.seed, repeats=args.repeats, horizon=args.horizon, continuation_depth=4, results=summary)
    if args.ogbench:
        report.update(proposal_critics=2, continuation_critics=2, continuation_temperature=0.3)
    result = json.dumps(report, indent=2)
    (args.results / f'{prefix}_summary.json').write_text(result + '\n')
    print(result, flush=True)


if __name__ == '__main__':
    main()
