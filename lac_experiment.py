"""Train the pinned LAC agent and its Scale CRL transplant on OGBench AntMaze."""

import argparse
import csv
from functools import partial
import json
import math
from pathlib import Path
import pickle
import random
import sys

import numpy as np


ROOT = Path(__file__).resolve().parent
DATASET = 'antmaze-giant-navigate-v0'
TASKS = tuple(range(1, 6))
DEPTHS = (4, 64)
METHODS = ('lac', 'scale-lac')
EVAL_STEPS = (100_000, 200_000)
EVAL_EPISODES = 50
SEED = 0


def make_config(config, depth):
    config.update(dict(critic_num_layers=depth, horizon_length=4, discount=0.995, lmbda=10.0))
    config['v_min'] = -1.0 / (1.0 - config['discount'])
    return config


def condition_observations(observations, goal):
    goals = np.broadcast_to(np.asarray(goal, dtype=observations.dtype), observations.shape)
    return np.concatenate((observations, goals), axis=-1)


def sample_tasks(samplers, goals, batch_size):
    assignments = np.random.randint(len(samplers), size=batch_size)
    batches, positions = [], []
    for task, (sample, goal) in enumerate(zip(samplers, goals, strict=True)):
        indices = np.flatnonzero(assignments == task)
        if indices.size == 0:
            continue
        batch = sample(indices.size)
        for field in ('observations', 'full_observations', 'next_observations'):
            if field in batch:
                batch[field] = condition_observations(batch[field], goal)
        batches.append(batch)
        positions.append(indices)
    original_order = np.argsort(np.concatenate(positions))
    return {key: np.concatenate([batch[key] for batch in batches])[original_order] for key in batches[0]}


def run_folder(root, method, depth, task):
    return root / f'{method}-d{depth}' / (f'task{task}' if task is not None else 'shared')


def evaluate(agent, env, task, episodes, goal):
    successes = 0
    training_rng = np.random.get_state()
    try:
        for episode in range(episodes):
            seed = SEED + 1_000 * task + episode
            # The maze uses global NumPy for initial position noise.
            np.random.seed(seed)
            env.action_space.seed(seed)
            obs, _ = env.reset(seed=seed)
            while True:
                actor_input = obs if goal is None else condition_observations(obs, goal)
                action = np.asarray(agent.sample_actions(actor_input))
                obs, _, terminated, truncated, info = env.step(action)
                if terminated or truncated:
                    successes += int(info['success'])
                    break
    finally:
        np.random.set_state(training_rng)
    return successes


def train(args):
    for path in (ROOT / '.lac', ROOT / '.ogbench-200k'):
        if not path.is_dir():
            raise FileNotFoundError('Run bash scripts/prepare_lac.sh first.')
    sys.path[:0] = [str(ROOT / '.lac'), str(ROOT / '.ogbench-200k')]
    import gymnasium
    import jax
    import ogbench
    from flax.serialization import to_state_dict
    from ogbench.relabel_utils import relabel_dataset
    from agents.lac import LACAgent, get_config
    from envs.ogbench_utils import load_dataset
    from utils.datasets import Dataset

    from ogbench_parallel import DataParallelCRL, benchmark_updates

    devices = jax.local_devices()
    if args.devices > len(devices):
        raise ValueError(f'Requested {args.devices} devices but JAX sees {len(devices)} on {jax.default_backend()}')
    devices = devices[:args.devices]
    config = make_config(get_config(), args.depth)
    if config.batch_size % len(devices):
        raise ValueError('The fixed global batch size of 256 must be divisible by the device count.')

    dataset_path = args.dataset_dir / f'{DATASET}.npz'
    if not dataset_path.is_file():
        args.dataset_dir.mkdir(parents=True, exist_ok=True)
        ogbench.download_datasets([DATASET], str(args.dataset_dir))
    raw = load_dataset(dataset_path, compact_dataset=False, add_info=True)
    qpos = raw.pop('qpos')
    for field in ('qvel', 'button_states'):
        raw.pop(field, None)

    random.seed(SEED)
    np.random.seed(SEED)
    task_ids = TASKS if args.method == 'scale-lac' else (args.task,)
    envs, samplers, goals = [], [], []
    try:
        for task in task_ids:
            name = f'antmaze-giant-singletask-task{task}-v0'
            env = gymnasium.make(name)
            envs.append(env)
            data = {'qpos': qpos}
            relabel_dataset(name, env, data)
            dataset = Dataset.create(**raw, rewards=data['rewards'], masks=data['masks'])
            samplers.append(partial(dataset.sample_sequence, sequence_length=config.horizon_length,
                                    discount=config.discount))
            env.action_space.seed(SEED + task)
            _, info = env.reset(seed=SEED + task)
            goals.append(info['goal'].astype(np.float32))
        del qpos, data
        np.random.seed(SEED)

        example_obs = raw['observations'][0]
        example_action = raw['actions'][0]
        if args.method == 'scale-lac':
            from lac_scale_networks import ScaleLACActor, ScaleLACCritic
            actor = ScaleLACActor(example_action.size, args.depth)
            critic = ScaleLACCritic(args.depth, config.num_atoms)
            example_obs = condition_observations(example_obs, goals[0])
            sampler = partial(sample_tasks, samplers, goals)
            network_overrides = dict(actor_def=actor, critic_def=critic)
        else:
            sampler = samplers[0]
            network_overrides = {}
        with jax.default_device(devices[0]):
            agent = LACAgent.create(SEED, example_obs, example_action, config, **network_overrides)
        parallel = DataParallelCRL(devices, config.batch_size) if args.devices > 1 else None
        if parallel:
            agent = parallel.place_agent(agent)
            update = parallel.update
        else:
            update = type(agent).update

        results_root = args.results_dir
        if args.benchmark_updates:
            results_root /= f'benchmark-{args.devices}devices'
        output = run_folder(results_root, args.method, args.depth, args.task)
        output.mkdir(parents=True, exist_ok=args.benchmark_updates > 0)
        metadata = dict(method=args.method, residual_depth=args.depth, task_ids=task_ids, seed=SEED,
                        dataset=str(dataset_path), updates=args.updates, eval_episodes=args.eval_episodes,
                        devices=[str(device) for device in devices], agent=config.to_dict())
        (output / 'config.json').write_text(json.dumps(metadata, indent=2) + '\n')
        print(f'{args.method} depth={args.depth} tasks={task_ids} batch={config.batch_size} '
              f'devices={devices} -> {output}', flush=True)

        if args.benchmark_updates:
            throughput = benchmark_updates(agent, update, sampler, config.batch_size, args.benchmark_updates)
            (output / 'throughput.json').write_text(json.dumps(throughput, indent=2) + '\n')
            print(json.dumps(throughput, indent=2))
            return

        with (output / 'eval.csv').open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(('step', 'task', 'success', 'successes', 'episodes'))
            for step in range(1, args.updates + 1):
                agent, metrics = update(agent, sampler(config.batch_size))
                if step == 1 or step % 10000 == 0:
                    loss = float(metrics['critic/critic_loss'])
                    if not math.isfinite(loss):
                        raise FloatingPointError(f'Non-finite critic loss at update {step}: {loss}')
                    print(f'{step}/{args.updates} critic loss={loss:.5f}', flush=True)
                if step not in EVAL_STEPS and step != args.updates:
                    continue
                cpu = jax.devices('cpu')[0]
                eval_agent = parallel.on_device(agent, cpu) if parallel else jax.device_put(agent, cpu)
                checkpoint = output / f'params_{step}.pkl'
                temporary = checkpoint.with_suffix('.tmp')
                with temporary.open('wb') as file:
                    pickle.dump(dict(agent=to_state_dict(jax.device_get(eval_agent))), file)
                temporary.replace(checkpoint)
                for task, env, goal in zip(task_ids, envs, goals, strict=True):
                    hits = evaluate(eval_agent, env, task, args.eval_episodes,
                                    goal=goal if args.method == 'scale-lac' else None)
                    writer.writerow((step, task, hits / args.eval_episodes, hits, args.eval_episodes))
                    stream.flush()
                    print(f'{step} task{task}: {hits}/{args.eval_episodes} successes', flush=True)
    finally:
        for env in envs:
            env.close()


def read_successes(paths):
    results = {}
    for path in paths:
        with path.open(newline='') as stream:
            for row in csv.DictReader(stream):
                key = int(row['step']), int(row['task'])
                episodes, hits = int(row['episodes']), int(row['successes'])
                if key in results or episodes != EVAL_EPISODES or not 0 <= hits <= episodes:
                    raise ValueError(f'Invalid or duplicate evaluation {key} in {path}')
                results[key] = hits / episodes
    expected = {(step, task) for step in EVAL_STEPS for task in TASKS}
    if results.keys() != expected:
        raise ValueError(f'Expected all 5 tasks at both evaluation steps, got {sorted(results)}')
    return {step: sum(results[step, task] for task in TASKS) / len(TASKS) for step in EVAL_STEPS}


def combine_results(root, reference):
    scores = {'scale-crl': {}}
    with reference.open(newline='') as stream:
        for row in csv.DictReader(stream):
            depth, step, success = int(row['depth']), int(row['step']), float(row['success'])
            if depth in DEPTHS and step in EVAL_STEPS:
                if (depth, step) in scores['scale-crl'] or not 0 <= success <= 1:
                    raise ValueError(f'Invalid or duplicate baseline score at depth {depth}, step {step}')
                scores['scale-crl'][depth, step] = success
    for method in METHODS:
        scores[method] = {}
        for depth in DEPTHS:
            tasks = TASKS if method == 'lac' else (None,)
            paths = [run_folder(root, method, depth, task) / 'eval.csv' for task in tasks]
            for step, success in read_successes(paths).items():
                scores[method][depth, step] = success

    rows = []
    for method, values in scores.items():
        for step in EVAL_STEPS:
            shallow, deep = (values[depth, step] for depth in DEPTHS)
            rows.append((method, step, shallow, deep, round(100 * (deep - shallow), 6)))
    path = root / 'depth_comparison.csv'
    with path.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('method', 'step', 'depth4_success', 'depth64_success', 'depth64_minus_depth4_pp'))
        writer.writerows(rows)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest='command', required=True)
    run = subcommands.add_parser('train')
    run.add_argument('--method', choices=METHODS, required=True)
    run.add_argument('--depth', type=int, choices=DEPTHS, required=True)
    run.add_argument('--task', type=int, choices=TASKS)
    run.add_argument('--dataset-dir', type=Path, default=ROOT / 'data')
    run.add_argument('--updates', type=int, default=EVAL_STEPS[-1])
    run.add_argument('--eval-episodes', type=int, default=EVAL_EPISODES)
    run.add_argument('--devices', type=int, default=1)
    run.add_argument('--benchmark-updates', type=int, default=0)
    compare = subcommands.add_parser('compare')
    compare.add_argument('--reference-csv', type=Path, required=True)
    for command in (run, compare):
        command.add_argument('--results-dir', type=Path, default=ROOT / 'runs/lac-200k')
    args = parser.parse_args()
    if args.command == 'compare':
        print(combine_results(args.results_dir, args.reference_csv))
        return
    if (args.method == 'lac') != (args.task is not None):
        run.error('--task is required for lac and is unavailable for the shared scale-lac policy')
    if min(args.devices, args.updates, args.eval_episodes) <= 0 or args.benchmark_updates < 0:
        run.error('devices, updates and eval-episodes must be positive, benchmark-updates must be nonnegative')
    train(args)


if __name__ == '__main__':
    main()
