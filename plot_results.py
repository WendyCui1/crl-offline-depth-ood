import argparse
import csv
from pathlib import Path

import matplotlib

from run import (DEPTHS, ENV_NAME, OGBENCH_CRITICS, OGBENCH_DEPTHS, OGBENCH_EVAL_STEPS,
                 OGBENCH_RESIDUAL_DEPTHS, PILOT_DEPTHS, PILOT_STEPS)


matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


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


def load_critic_reference(path, depths, expected_steps):
    values = {}
    with path.open(newline='') as stream:
        for row in csv.DictReader(stream):
            depth, step = int(row['depth']), int(row['step'])
            if depth not in depths or step not in expected_steps:
                continue
            value = float(row['success'])
            key = (depth, step)
            if key in values or not 0 <= value <= 1:
                raise ValueError(f'Invalid or duplicate reference row for depth {depth} at step {step} in {path}')
            values[key] = value
    curves = {}
    for depth in depths:
        missing = [step for step in expected_steps if (depth, step) not in values]
        if missing:
            raise ValueError(f'{path} is missing reference steps {missing} for depth {depth}')
        curves[2, depth] = list(expected_steps), [values[depth, step] for step in expected_steps]
    return curves


def critic_comparison_rows(curves, depths, steps):
    shallow = min(depths)
    rows = []
    for index, step in enumerate(steps):
        shallow_gain = curves[5, shallow][1][index] - curves[2, shallow][1][index]
        for depth in depths:
            k2, k5 = (curves[k, depth][1][index] for k in OGBENCH_CRITICS)
            rows.append(dict(step=step, depth=depth, k2_success=k2, k5_success=k5,
                             k5_minus_k2_pp=round(100 * (k5-k2), 6),
                             depth_gap_shrinkage_pp=round(100 * (k5-k2-shallow_gain), 6)))
    return rows


def main():
    parser = argparse.ArgumentParser(description='Plot the OGBench 200k experiment, short pilot or full depth sweep.')
    parser.add_argument('results_dir', type=Path)
    method = parser.add_mutually_exclusive_group()
    method.add_argument('--pilot', action='store_true')
    method.add_argument('--ogbench', action='store_true')
    parser.add_argument('--depths', choices=OGBENCH_DEPTHS, type=int, nargs='+',
                        help='Select OGBench jobs to plot, with 0 denoting the baseline.')
    parser.add_argument('--compare-critics', action='store_true', help='Compare K=2 and K=5 at matched depths.')
    reference = parser.add_mutually_exclusive_group()
    reference.add_argument('--reference-results', type=Path, help='Directory containing the earlier K=2 jobs.')
    reference.add_argument('--reference-csv', type=Path, help='Confirmed K=2 scores with depth,step,success columns.')
    args = parser.parse_args()
    if args.depths and (not args.ogbench or len(set(args.depths)) != len(args.depths)):
        parser.error('--depths requires --ogbench and distinct values')
    if args.compare_critics and not args.ogbench:
        parser.error('--compare-critics requires --ogbench')
    if (args.reference_results or args.reference_csv) and not args.compare_critics:
        parser.error('reference arguments require --compare-critics')
    if args.compare_critics:
        kinds, depths, expected = OGBENCH_CRITICS, args.depths or OGBENCH_RESIDUAL_DEPTHS, OGBENCH_EVAL_STEPS[1:]
    elif args.ogbench:
        kinds, depths, expected = (2,), args.depths or OGBENCH_DEPTHS, OGBENCH_EVAL_STEPS
    elif args.pilot:
        kinds, depths, expected = (1,), PILOT_DEPTHS, PILOT_STEPS
    else:
        kinds, depths, expected = (1, 2), DEPTHS, (1, *range(100_000, 1_000_001, 100_000))
    try:
        if args.compare_critics:
            curves = load_critic_reference(args.reference_csv, depths, expected) if args.reference_csv else {}
            for k in kinds:
                for depth in depths:
                    if (k, depth) not in curves:
                        root = (args.reference_results or args.results_dir) if k == 2 else args.results_dir
                        steps, successes = load_curve(root, k, depth, OGBENCH_EVAL_STEPS)
                        curves[k, depth] = steps[1:], successes[1:]
        else:
            curves = {(k, d): load_curve(args.results_dir, k, d, expected) for k in kinds for d in depths}
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))

    figure, axes = plt.subplots(1, len(kinds), figsize=(5 * len(kinds), 4), sharey=True,
                               layout='constrained', squeeze=False)
    axes = axes[0]
    colors = plt.get_cmap('cividis')
    upper = min(1.0, max(0.2, 1.1 * max(max(values) for _, values in curves.values()))) if args.ogbench else 1.0
    for k, ax in zip(kinds, axes):
        for index, depth in enumerate(depths):
            steps, successes = curves[k, depth]
            if args.ogbench:
                label = f'+{depth} residual layers' if depth else 'Original MLP'
            else:
                label = f'Depth {depth}'
            ax.plot(steps, successes, color=colors(0.15 + index * 0.2), label=label)
        title = 'Scaling CRL (1 critic, no BC)' if k == 1 else 'OGBench CRL (2 critics, DDPG+BC)'
        if args.compare_critics:
            title = f'OGBench CRL · {k} critics'
        elif args.ogbench:
            title = 'OGBench CRL · 200k updates'
        ax.set(title=title, xlabel='Gradient updates', ylim=(0, upper))
        if args.ogbench:
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
        ax.ticklabel_format(style='plain', axis='x')
        ax.grid(alpha=0.25)
    axes[0].set_ylabel('Mean success across 5 goals')
    axes[-1].legend()
    figure.suptitle(f'{ENV_NAME} · seed 0')
    image_name = 'critic_comparison.png' if args.compare_critics else 'success.png'
    figure.savefig(args.results_dir / image_name, dpi=180)

    if args.compare_critics:
        rows = critic_comparison_rows(curves, depths, expected)
        with (args.results_dir / 'critic_comparison.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        return

    with (args.results_dir / 'final_success.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['critics', 'depth', 'steps', 'success'])
        for (critics, depth), (steps, successes) in curves.items():
            writer.writerow([critics, depth, steps[-1], successes[-1]])


if __name__ == '__main__':
    main()
