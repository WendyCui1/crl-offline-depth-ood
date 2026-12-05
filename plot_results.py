import argparse
import csv
from pathlib import Path

import matplotlib

from run import DEPTHS, ENV_NAME, PILOT_DEPTHS, PILOT_STEPS


matplotlib.use('Agg')
import matplotlib.pyplot as plt


def run_dir(root, critics, depth):
    job = root / f'k{critics}-d{depth}'
    status = job / 'exit_code'
    if not status.is_file() or status.read_text().strip() != '0':
        raise ValueError(f'{job} has no successful exit status')
    files = list(job.glob('*/*/*/eval.csv'))
    if len(files) != 1:
        raise ValueError(f'{job} must contain exactly one OGBench eval.csv')
    return files[0].parent


def load_curve(root, critics, depth, expected_steps):
    path = run_dir(root, critics, depth) / 'eval.csv'
    with path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    steps = [int(row['step']) for row in rows]
    successes = [float(row['evaluation/overall_success']) for row in rows]
    if tuple(steps) != expected_steps or any(not 0 <= rate <= 1 for rate in successes):
        raise ValueError(f'{path} does not contain the expected evaluation steps {expected_steps}')
    return steps, successes


def main():
    parser = argparse.ArgumentParser(description='Plot the short pilot or the full depth sweep.')
    parser.add_argument('results_dir', type=Path)
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args()
    kinds = (1,) if args.pilot else (1, 2)
    depths = PILOT_DEPTHS if args.pilot else DEPTHS
    expected = PILOT_STEPS if args.pilot else (1, *range(100_000, 1_000_001, 100_000))
    try:
        curves = {(k, d): load_curve(args.results_dir, k, d, expected) for k in kinds for d in depths}
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))

    figure, axes = plt.subplots(1, len(kinds), figsize=(5 * len(kinds), 4), sharey=True,
                               layout='constrained', squeeze=False)
    axes = axes[0]
    colors = plt.get_cmap('cividis')
    for k, ax in enumerate(axes, start=1):
        for index, depth in enumerate(depths):
            steps, successes = curves[k, depth]
            ax.plot(steps, successes, color=colors(0.15 + index * 0.2), label=f'Depth {depth}')
        title = 'Scaling CRL (1 critic, no BC)' if k == 1 else 'OGBench CRL (2 critics, DDPG+BC)'
        ax.set(title=title, xlabel='Gradient updates', ylim=(0, 1))
        ax.ticklabel_format(style='plain', axis='x')
        ax.grid(alpha=0.25)
    axes[0].set_ylabel('Mean success across 5 goals')
    axes[-1].legend()
    figure.suptitle(f'{ENV_NAME} · seed 0')
    figure.savefig(args.results_dir / 'success.png', dpi=180)

    with (args.results_dir / 'final_success.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['critics', 'depth', 'steps', 'success'])
        for (critics, depth), (steps, successes) in curves.items():
            writer.writerow([critics, depth, steps[-1], successes[-1]])


if __name__ == '__main__':
    main()
