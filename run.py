import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
IMPLS = ROOT / '.ogbench' / 'impls'
ENV_NAME = 'antmaze-giant-navigate-v0'
DEPTHS = (4, 8, 16, 32, 64)
PILOT_DEPTHS = (4, 64)
PILOT_STEPS = (50_000, 100_000, 150_000, 200_000)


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


def main():
    parser = argparse.ArgumentParser(description='Run Scaling CRL (1 critic) or OGBench CRL (2 critics).')
    parser.add_argument('--critics', choices=(1, 2), type=int, required=True)
    parser.add_argument('--depths', choices=DEPTHS, type=int, nargs='+')
    parser.add_argument('--gpus', help='Comma-separated CUDA GPU identifiers, one for each depth.')
    parser.add_argument('--dataset-dir', type=Path, default=Path.home() / '.ogbench' / 'data')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--plan', action='store_true', help='Print the commands without creating output or running them.')
    parser.add_argument('--smoke', action='store_true', help='Run two updates with minimal evaluation.')
    parser.add_argument('--pilot', action='store_true', help='Run the no-BC depth 4/64 comparison for 200k updates.')
    parser.add_argument('--cpu', action='store_true', help='Use CPU for a single smoke-test job.')
    args = parser.parse_args()
    depths = args.depths or (PILOT_DEPTHS if args.pilot else DEPTHS)
    if args.pilot and (args.critics != 1 or not set(depths).issubset(PILOT_DEPTHS)):
        parser.error('--pilot uses --critics 1 and depths 4 and/or 64')

    if len(set(depths)) != len(depths):
        parser.error('--depths must not contain duplicates')
    gpu_ids = (args.gpus or os.environ.get('CUDA_VISIBLE_DEVICES') or '0,1,2,3,4').split(',')
    if args.cpu and (not args.smoke or len(depths) != 1 or args.gpus):
        parser.error('--cpu requires --smoke and a single depth, with no --gpus')
    if not args.cpu and (len(gpu_ids) < len(depths) or len(set(gpu_ids)) != len(gpu_ids)
                         or any(not gpu or gpu != gpu.strip() for gpu in gpu_ids)):
        parser.error('provide at least one distinct GPU identifier for each requested depth')

    mode = 'smoke' if args.smoke else 'pilot' if args.pilot else 'full'
    output_root = (args.output or ROOT / 'runs' / mode).resolve()
    dataset_dir = args.dataset_dir.expanduser().resolve()
    jobs = []
    for index, depth in enumerate(depths):
        output = output_root / f'k{args.critics}-d{depth}'
        command = training_command(args.critics, depth, output, args.smoke, args.pilot)
        settings = {
            'JAX_PLATFORMS': 'cpu' if args.cpu else 'cuda,cpu',
            'WANDB_MODE': 'disabled',
            'OGBENCH_DATASET_DIR': str(dataset_dir),
            'PYTHONPATH': str(ROOT),
        }
        if not args.cpu:
            settings['CUDA_VISIBLE_DEVICES'] = gpu_ids[index]
        print(f'{output.name}  {shlex.join([*(f"{k}={v}" for k, v in settings.items()), *command])}', flush=True)
        jobs.append((output, settings, command))
    if args.plan:
        return 0

    if not (IMPLS / 'main.py').is_file():
        parser.error('prepare OGBench first with bash scripts/prepare.sh')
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
                process = subprocess.Popen(command, cwd=IMPLS, env={**os.environ, **settings},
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
