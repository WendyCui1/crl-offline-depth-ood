import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
IMPLS = ROOT / '.ogbench' / 'impls'
OGBENCH_IMPLS = ROOT / '.ogbench-200k' / 'impls'
ENV_NAME = 'antmaze-giant-navigate-v0'
DEPTHS = (4, 8, 16, 32, 64)
PILOT_DEPTHS = (4, 64)
PILOT_STEPS = (50_000, 100_000, 150_000, 200_000)
OGBENCH_CRITICS = (2, 5)
OGBENCH_RESIDUAL_DEPTHS = (4, 16, 64)
OGBENCH_DEPTHS = (0, *OGBENCH_RESIDUAL_DEPTHS)
OGBENCH_EVAL_STEPS = (1, 100_000, 200_000)


def training_command(critics, depth, output, smoke, pilot=False):
    if critics == 1:
        agent = [f'--agent={ROOT / "scaling_crl.py"}', f'--agent.depth={depth}']
    else:
        hidden_dims = (512,) * depth
        agent = [
            '--agent=agents/crl.py', '--agent.alpha=0.1', '--agent.discount=0.995',
            f'--agent.actor_hidden_dims={hidden_dims}', f'--agent.value_hidden_dims={hidden_dims}',
        ]
    evaluation = ['--eval_episodes=50']
    if pilot:
        evaluation += [
            f'--train_steps={PILOT_STEPS[-1]}', f'--eval_interval={PILOT_STEPS[0]}',
            f'--save_interval={PILOT_STEPS[0]}', '--eval_at_start=false', '--paired_eval_seed=0',
            '--early_eval_episodes=20', f'--early_eval_steps={PILOT_STEPS[1]}',
        ]
    if smoke:
        evaluation = ['--train_steps=2', '--eval_interval=2', '--log_interval=2', '--save_interval=2',
                      '--eval_tasks=1', '--eval_episodes=1', '--agent.batch_size=16']
        if pilot:
            evaluation += ['--paired_eval_seed=0', '--early_eval_episodes=2', '--early_eval_steps=1']
    return [
        sys.executable, '-u', 'main.py',
        f'--env_name={ENV_NAME}', '--seed=0', *agent,
        f'--run_group=k{critics}-d{depth}', f'--save_dir={output}',
        '--video_episodes=0',
        *evaluation,
    ]


def ogbench_training_command(depth, output, smoke, devices_per_job=1, benchmark_updates=0, critics=2):
    architecture = [f'--agent.residual_depth={depth}'] if depth else []
    budget = ['--train_steps=200000', '--save_interval=200000', '--eval_episodes=50']
    if smoke:
        budget = ['--train_steps=2', '--eval_interval=2', '--log_interval=2', '--save_interval=2',
                  '--eval_tasks=1', '--eval_episodes=1', '--agent.batch_size=16']
    devices = [f'--data_parallel_devices={devices_per_job}'] if devices_per_job > 1 else []
    benchmark = [f'--benchmark_updates={benchmark_updates}'] if benchmark_updates else []
    ensemble = [f'--agent.num_critics={critics}'] if critics != 2 else []
    return [
        sys.executable, '-u', 'main.py', f'--env_name={ENV_NAME}', '--seed=0',
        '--agent=agents/crl.py', '--agent.alpha=0.1', '--agent.discount=0.995', *architecture, *ensemble,
        f'--run_group=k{critics}-d{depth}', f'--save_dir={output}', '--video_episodes=0', *budget, *devices, *benchmark,
    ]


def main():
    parser = argparse.ArgumentParser(description='Run Scaling CRL (1 critic) or OGBench CRL (2 or 5 critics).')
    parser.add_argument('--critics', choices=(1, *OGBENCH_CRITICS), type=int)
    parser.add_argument('--depths', choices=(0, *DEPTHS), type=int, nargs='+')
    parser.add_argument('--gpus', help='Comma-separated CUDA GPU identifiers, grouped in job order.')
    parser.add_argument('--devices-per-job', type=int, default=1,
                        help='Number of GPUs training each OGBench job together.')
    parser.add_argument('--benchmark-updates', type=int, default=0,
                        help='Time this many OGBench updates after warmup, without evaluation.')
    parser.add_argument('--dataset-dir', type=Path, default=Path.home() / '.ogbench' / 'data')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--plan', action='store_true', help='Print the commands without creating output or running them.')
    parser.add_argument('--smoke', action='store_true', help='Run two updates with minimal evaluation.')
    method = parser.add_mutually_exclusive_group()
    method.add_argument('--pilot', action='store_true', help='Run the no-BC depth 4/64 comparison for 200k updates.')
    method.add_argument('--ogbench', action='store_true',
                        help='Run OGBench CRL for 200k updates (original MLP by default).')
    parser.add_argument('--cpu', action='store_true', help='Use CPU for a single smoke-test job.')
    args = parser.parse_args()
    critics = (args.critics or 2) if args.ogbench else args.critics
    if args.ogbench and critics not in OGBENCH_CRITICS:
        parser.error('--ogbench uses 2 or 5 critics')
    if not args.ogbench and (critics not in (1, 2) or (args.pilot and critics != 1)):
        parser.error('specify --critics 1 or 2, or use --ogbench; --pilot uses --critics 1')
    allowed_depths = OGBENCH_DEPTHS if args.ogbench else PILOT_DEPTHS if args.pilot else DEPTHS
    if args.ogbench:
        default_depths = OGBENCH_RESIDUAL_DEPTHS if critics == 5 else (0,)
    else:
        default_depths = allowed_depths
    depths = args.depths or default_depths
    if not set(depths).issubset(allowed_depths):
        parser.error(f'allowed depths in this mode are {allowed_depths}')
    if args.devices_per_job < 1 or args.benchmark_updates < 0:
        parser.error('--devices-per-job must be positive and --benchmark-updates must be nonnegative')
    if not args.ogbench and (args.devices_per_job != 1 or args.benchmark_updates):
        parser.error('multi-GPU training and benchmarking require --ogbench')
    if args.smoke and args.benchmark_updates:
        parser.error('--smoke and --benchmark-updates are mutually exclusive')

    if len(set(depths)) != len(depths):
        parser.error('--depths must not contain duplicates')
    gpu_ids = (args.gpus or os.environ.get('CUDA_VISIBLE_DEVICES') or '0,1,2,3,4').split(',')
    if args.cpu and (not args.smoke or len(depths) != 1 or args.gpus or args.devices_per_job != 1):
        parser.error('--cpu requires --smoke and a single depth, with no --gpus')
    required_gpus = len(depths) * args.devices_per_job
    if not args.cpu and (len(gpu_ids) < required_gpus or len(set(gpu_ids)) != len(gpu_ids)
                         or any(not gpu or gpu != gpu.strip() for gpu in gpu_ids)):
        parser.error(f'provide at least {required_gpus} distinct GPU identifiers for these jobs')

    mode = 'ogbench-200k' if args.ogbench else 'pilot' if args.pilot else 'full'
    if args.smoke:
        mode = 'ogbench-smoke' if args.ogbench else 'smoke'
    if args.benchmark_updates:
        mode = f'ogbench-benchmark-{args.devices_per_job}gpu'
    output_root = (args.output or ROOT / 'runs' / mode).resolve()
    dataset_dir = args.dataset_dir.expanduser().resolve()
    impls = OGBENCH_IMPLS if args.ogbench else IMPLS
    jobs = []
    for index, depth in enumerate(depths):
        output = output_root / f'k{critics}-d{depth}'
        if args.ogbench:
            command = ogbench_training_command(depth, output, args.smoke, args.devices_per_job,
                                              args.benchmark_updates, critics)
        else:
            command = training_command(critics, depth, output, args.smoke, args.pilot)
        settings = {
            'JAX_PLATFORMS': 'cpu' if args.cpu else 'cuda,cpu',
            'WANDB_MODE': 'disabled',
            'OGBENCH_DATASET_DIR': str(dataset_dir),
            'PYTHONPATH': str(ROOT),
        }
        if not args.cpu:
            offset = index * args.devices_per_job
            settings['CUDA_VISIBLE_DEVICES'] = ','.join(gpu_ids[offset:offset + args.devices_per_job])
        print(f'{output.name}  {shlex.join([*(f"{k}={v}" for k, v in settings.items()), *command])}', flush=True)
        jobs.append((output, settings, command))
    if args.plan:
        return 0

    if not (impls / 'main.py').is_file():
        setup = 'bash scripts/prepare.sh --ogbench' if args.ogbench else 'bash scripts/prepare.sh'
        parser.error(f'prepare OGBench first with {setup}')
    if (args.devices_per_job > 1 or args.benchmark_updates) and 'data_parallel_devices' not in (impls / 'main.py').read_text():
        parser.error('refresh the prepared OGBench source with bash scripts/prepare.sh --ogbench')
    if critics == 5 and 'num_critics' not in (impls / 'agents' / 'crl.py').read_text():
        parser.error('refresh the prepared OGBench source with bash scripts/prepare.sh --ogbench')
    for name in (f'{ENV_NAME}.npz', f'{ENV_NAME}-val.npz'):
        if not (dataset_dir / name).is_file():
            parser.error(f'Missing dataset {dataset_dir / name}. Stage the train and validation files before launching.')
    for output, _, _ in jobs:
        if output.exists():
            parser.error(f'{output} already exists. Select a fresh --output or only the remaining depths.')

    processes = []
    try:
        for output, settings, command in jobs:
            output.mkdir(parents=True)
            (output / 'command.json').write_text(json.dumps({'env': settings, 'argv': command}, indent=2) + '\n')
            with (output / 'console.log').open('w') as log:
                process = subprocess.Popen(command, cwd=impls, env={**os.environ, **settings},
                                           stdout=log, stderr=subprocess.STDOUT)
            processes.append((output, process))

        any_failed = False
        for output, process in processes:
            status = process.wait()
            (output / 'exit_code').write_text(f'{status}\n')
            print(f'{output.name} exited with {status} ({output / "console.log"})', flush=True)
            any_failed |= status != 0
        return int(any_failed)
    finally:
        for _, process in processes:
            if process.poll() is None:
                process.terminate()
                process.wait()


if __name__ == '__main__':
    sys.exit(main())
