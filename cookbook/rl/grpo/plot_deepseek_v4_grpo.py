# Copyright (c) ModelScope Contributors. All rights reserved.
"""Plot per-step DSV4 GRPO curves from a cookbook output directory (also supports rollout-only runs)."""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path


def read_rollout(path):
    groups = defaultdict(set)
    samples = tokens = truncated = 0
    reward_sum = 0.0
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            reward = row['reward']
            groups[row['group_key']].add(reward)
            reward_sum += reward
            samples += 1
            tokens += len(row['response_token_ids'])
            truncated += row['stop_reason'] == 'length'
    if not samples:
        raise ValueError(f'Empty rollout file: {path}')
    return {
        'Mean reward (answer accuracy)': reward_sum / samples,
        'Groups with mixed rewards (fraction)': sum(len(values) > 1 for values in groups.values()) / len(groups),
        'Mean response length (tokens)': tokens / samples,
        'Truncated responses (fraction)': truncated / samples,
    }


def plot_run(directory):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    by_step = {}
    for path in (directory / 'rollouts').glob('step-*.jsonl'):
        step = int(path.stem.removeprefix('step-'))
        by_step[step] = read_rollout(path)
    for path in (directory / 'metrics').glob('step-*.json'):
        record = json.loads(path.read_text(encoding='utf-8'))
        values = by_step.setdefault(record['step'], {})
        for key, title in [('loss', 'Actor loss'), ('grad_norm', 'Gradient norm'), ('learning rate', 'Learning rate')]:
            if key in record['actor']:
                values[title] = float(record['actor'][key])
        for phase in ('sample', 'train', 'sync', 'step'):
            values[f'{phase.capitalize()} time (s)'] = record[f'{phase}_seconds']
    if not by_step:
        raise ValueError(f'No rollouts/step-*.jsonl or metrics/step-*.json in {directory}')
    steps = sorted(by_step)
    titles = list(dict.fromkeys(title for step in steps for title in by_step[step]))
    rows = math.ceil(len(titles) / 2)
    fig, axes = plt.subplots(rows, 2, figsize=(12, 2.7 * rows), constrained_layout=True, squeeze=False)
    for ax, title in zip(axes.flat, titles):
        ax.plot(steps, [by_step[step].get(title, math.nan) for step in steps], marker='.', linewidth=1.2)
        ax.set(title=title, xlabel='Training step')
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=0.2)
    if len(titles) % 2:
        axes.flat[-1].set_visible(False)
    output = directory / 'training-curves.png'
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output_dir', type=Path, help='Value of --output-dir from deepseek_v4_ascend.py.')
    print(plot_run(parser.parse_args().output_dir))
