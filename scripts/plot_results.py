from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / 'results/fhcl_v2/standard/seed_2026/full'
MODELS = ('FHCL', 'LightGCN', 'BPRMF')
METRIC_KEYS = tuple(f'{name}@{k}' for name in ('HR', 'NDCG') for k in (10, 20, 50))
MODEL_COLORS = {'FHCL': '#24638A', 'LightGCN': '#C77732', 'BPRMF': '#4D7949'}
MODEL_STYLES = {'FHCL': '-', 'LightGCN': '--', 'BPRMF': '-.'}
LOSS_LABELS = {
    'recommendation_bpr': '融合 BPR', 'generated_bpr': '生成视图 BPR',
    'denoised_bpr': '去噪视图 BPR', 'reconstruction': '重建',
    'kl': 'KL', 'expected_l0': '期望 L0', 'contrastive': '对比损失',
    'explicit_l2': '显式 L2',
}
NUMBER = r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?'
EPOCH_PATTERN = re.compile(
    rf'\bEpoch\s+(\d+)\s+loss=({NUMBER})\s+\[({NUMBER})\s+s\]'
    rf'\s+dev=\(([^)]*)\)\s+\[({NUMBER})\s+s\]'
)
METRIC_PATTERN = re.compile(rf'([A-Z]+@\d+):\s*({NUMBER})')


class PlotInputError(ValueError):
    """An input is incomplete, inconsistent, or cannot support a truthful plot."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def finite(value, description: str, probability=False) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise PlotInputError(f'{description}: invalid numeric value {value!r}') from exc
    if not math.isfinite(number) or (probability and not 0 <= number <= 1):
        raise PlotInputError(f'{description}: nonfinite or out-of-range value {number}')
    return number


def parse_metric_text(text: str) -> dict[str, float]:
    return {key: finite(value, key, probability=True)
            for key, value in METRIC_PATTERN.findall(text)}


def parse_log(path: Path) -> dict:
    text = path.read_text(encoding='utf-8-sig')
    if ' END:' not in text or 'Traceback (most recent call last)' in text:
        raise PlotInputError(f'Expected a successfully completed log: {path}')
    epochs = []
    pending_diagnostics = None
    pending_inference = None
    post_training = False
    final_gates = None
    best_epoch = None
    final_metrics = {}
    for line in text.splitlines():
        if 'Best Iter(dev)=' in line:
            match = re.search(r'Best Iter\(dev\)=\s*(\d+)', line)
            if match:
                best_epoch = int(match.group(1))
                post_training = True
        if 'FHCL epoch diagnostics:' in line:
            pending_diagnostics = json.loads(line.split('FHCL epoch diagnostics:', 1)[1])
        if 'FHCL inference gate diagnostics:' in line:
            gates = json.loads(line.split('FHCL inference gate diagnostics:', 1)[1])
            if post_training:
                final_gates = gates
            else:
                pending_inference = gates
        match = EPOCH_PATTERN.search(line)
        if match:
            epoch = int(match.group(1))
            if epochs and epoch != epochs[-1]['epoch'] + 1:
                raise PlotInputError(f'Nonconsecutive or mixed epoch records: {path}')
            if not epochs and epoch != 1:
                raise PlotInputError(f'Training curve does not start at epoch 1: {path}')
            epochs.append({
                'epoch': epoch,
                'training_loss': finite(match.group(2), 'training loss'),
                'training_seconds': finite(match.group(3), 'training time'),
                'validation': parse_metric_text(match.group(4)),
                'evaluation_seconds': finite(match.group(5), 'evaluation time'),
                'diagnostics': pending_diagnostics,
                'validation_gates': pending_inference if pending_diagnostics is not None else None,
            })
            pending_diagnostics = None
            pending_inference = None
        for phase, label in [('dev', 'Dev  After Training:'), ('test', 'Test After Training:')]:
            if label in line:
                final_metrics[phase] = parse_metric_text(line.split(label, 1)[1])
    if not epochs or best_epoch not in {row['epoch'] for row in epochs}:
        raise PlotInputError(f'Missing training history or best epoch: {path}')
    for row in epochs:
        if 'NDCG@10' not in row['validation']:
            raise PlotInputError(f'Missing validation NDCG@10 in {path}, epoch {row["epoch"]}')
    return {'epochs': epochs, 'best_epoch': best_epoch, 'final_metrics': final_metrics,
            'final_checkpoint_gates': final_gates}


def read_metrics(path: Path) -> list[dict]:
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        needed = {'dataset', 'model', 'phase', *METRIC_KEYS}
        if not needed <= set(reader.fieldnames or []):
            raise PlotInputError(f'Missing metrics.csv columns: {sorted(needed-set(reader.fieldnames or []))}')
        records = []
        identities = set()
        for raw in reader:
            identity = raw['dataset'], raw['model'], raw['phase']
            if identity in identities:
                raise PlotInputError(f'Duplicate metric record: {identity}')
            identities.add(identity)
            if raw['phase'] not in ('dev', 'test'):
                raise PlotInputError(f'Unknown result phase: {raw["phase"]}')
            records.append({'dataset': raw['dataset'], 'model': raw['model'], 'phase': raw['phase'],
                            **{key: finite(raw[key], key, probability=True) for key in METRIC_KEYS}})
    if not records:
        raise PlotInputError('metrics.csv contains no records')
    return records


def read_inputs(directory: Path, phase: str) -> tuple[dict, dict[str, str]]:
    metrics_path = directory / 'metrics.csv'
    config_path = directory / 'configuration.json'
    history_path = directory / 'run_history.json'
    for path in (metrics_path, config_path, history_path):
        if not path.is_file():
            raise PlotInputError(f'Missing input: {path}')
    config = json.loads(config_path.read_text(encoding='utf-8-sig'))
    records = read_metrics(metrics_path)
    datasets = list(config['datasets'])
    selected = {(row['dataset'], row['model']): row for row in records if row['phase'] == phase}
    expected = {(dataset, model) for dataset in datasets for model in MODELS}
    if set(selected) != expected:
        raise PlotInputError(f'Expected one {phase} record for each dataset/model; '
                             f'missing={sorted(expected-set(selected))}, extra={sorted(set(selected)-expected)}')
    sources = [metrics_path, config_path, history_path]
    logs = {}
    for dataset in datasets:
        logs[dataset] = {}
        for model in MODELS:
            path = directory / 'log' / dataset / f'{model}.txt'
            if not path.is_file():
                raise PlotInputError(f'Missing log: {path}')
            sources.append(path)
            log = parse_log(path)
            final = log['final_metrics'].get(phase, {})
            for key in METRIC_KEYS:
                if key not in final or abs(final[key]-selected[(dataset, model)][key]) > .000051:
                    raise PlotInputError(f'CSV and final log disagree: {dataset}/{model}/{phase}/{key}')
            logs[dataset][model] = log
    history = json.loads(history_path.read_text(encoding='utf-8-sig'))
    durations = {}
    for row in history:
        if row.get('step') not in {f'{dataset} / {model}' for dataset, model in expected}:
            continue
        if row.get('return_code') != 0:
            raise PlotInputError(f'Failed model run in history: {row["step"]}')
        if row['step'] in durations:
            raise PlotInputError(f'Duplicate model timing in history: {row["step"]}')
        elapsed = (datetime.fromisoformat(row['finished_utc'])-
                   datetime.fromisoformat(row['started_utc'])).total_seconds()
        if elapsed <= 0:
            raise PlotInputError(f'Invalid timing: {row["step"]}')
        durations[row['step']] = elapsed
    if set(durations) != {f'{dataset} / {model}' for dataset, model in expected}:
        raise PlotInputError('run_history.json is missing completed model timings')
    hashes = {str(path): sha256(path) for path in sources}
    return {'configuration': config, 'datasets': datasets, 'models': list(MODELS),
            'phase': phase, 'metrics': records, 'logs': logs, 'run_seconds': durations}, hashes


def setup_matplotlib():
    try:
        import matplotlib
        matplotlib.use('Agg')
        from matplotlib import font_manager
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise PlotInputError('Plotting needs matplotlib; install the project requirements first.') from exc
    candidates = [Path('C:/Windows/Fonts/msyh.ttc'), Path('C:/Windows/Fonts/simhei.ttf'),
                  Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'),
                  Path('/System/Library/Fonts/PingFang.ttc')]
    font_name = None
    for path in candidates:
        if path.is_file():
            font_manager.fontManager.addfont(str(path))
            font_name = font_manager.FontProperties(fname=str(path)).get_name()
            break
    if font_name is None:
        installed = {font.name for font in font_manager.fontManager.ttflist}
        font_name = next((name for name in ['Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC',
                                           'Source Han Sans CN', 'WenQuanYi Micro Hei'] if name in installed), None)
    if font_name is None:
        raise PlotInputError('A Chinese font is required; install Noto Sans CJK or a comparable Chinese font.')
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': [font_name, 'DejaVu Sans'],
                         'axes.unicode_minus': False, 'font.size': 10, 'axes.titlesize': 12,
                         'axes.labelsize': 10, 'legend.fontsize': 9, 'axes.spines.top': False,
                         'axes.spines.right': False,
                         'savefig.facecolor': 'white', 'figure.facecolor': 'white'})
    return plt, matplotlib.__version__, font_name


def short_name(dataset):
    return {'Grocery_and_Gourmet_Food': 'Grocery', 'MovieLens_1M': 'MovieLens-1M'}.get(dataset, dataset)


def metric_row(data, dataset, model):
    return next(row for row in data['metrics']
                if (row['dataset'], row['model'], row['phase']) == (dataset, model, data['phase']))


def axes_row(plt, count, height=4.2):
    fig, axes = plt.subplots(1, count, figsize=(6.1*count, height), squeeze=False)
    return fig, list(axes[0])


def decorate(ax, ylabel, xlabel='训练轮次'):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(axis='y', alpha=.22, linewidth=.7)
    ax.set_axisbelow(True)
    if xlabel == '训练轮次':
        from matplotlib.ticker import MaxNLocator
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))


def save_figure(plt, fig, name, destination, dpi, produced):
    path = destination / f'{name}.png'
    fig.savefig(path, dpi=dpi, bbox_inches='tight', format='png')
    produced.append(path)
    plt.close(fig)


def plot_metrics(plt, data, destination, dpi, produced):
    datasets = data['datasets']
    fig, axes = plt.subplots(len(datasets), 2, figsize=(12.8, 4.0*len(datasets)), squeeze=False)
    for row_index, dataset in enumerate(datasets):
        for column, metric in enumerate(('HR', 'NDCG')):
            ax = axes[row_index, column]
            maxima = []
            for model_index, model in enumerate(MODELS):
                values = [metric_row(data, dataset, model)[f'{metric}@{k}'] for k in (10, 20, 50)]
                maxima.extend(values)
                bars = ax.bar([x+(model_index-1)*.25 for x in range(3)], values, width=.23,
                              color=MODEL_COLORS[model], label=model)
                ax.bar_label(bars, labels=[f'{value:.4f}' for value in values], padding=3, fontsize=8)
            ax.set_xticks(range(3), ['10', '20', '50'])
            ax.set_ylim(0, max(maxima)*1.17+.015)
            ax.set_title(f'{short_name(dataset)}  {metric}@K')
            decorate(ax, f'{metric}@K', '推荐列表长度 K')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    phase = '测试集' if data['phase'] == 'test' else '验证集'
    fig.suptitle(f'{phase}推荐指标对比', fontsize=15, y=.995)
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, .965), ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .94))
    save_figure(plt, fig, 'metrics_comparison', destination, dpi, produced)


def plot_training(plt, data, destination, dpi, produced):
    for kind, name, title, ylabel in [
        ('validation', 'validation_curves', '逐轮验证 NDCG@10', '验证 NDCG@10'),
        ('training_loss', 'training_losses', '各模型训练损失', '训练损失'),
    ]:
        fig, axes = axes_row(plt, len(data['datasets']))
        for ax, dataset in zip(axes, data['datasets']):
            all_values = []
            for model in MODELS:
                history = data['logs'][dataset][model]
                epochs = history['epochs']
                values = [row['validation']['NDCG@10'] if kind == 'validation' else row[kind] for row in epochs]
                all_values.extend(values)
                label = model+(f'（最佳第 {history["best_epoch"]} 轮）' if kind == 'validation' else '')
                ax.plot([row['epoch'] for row in epochs], values, color=MODEL_COLORS[model],
                        linestyle=MODEL_STYLES[model], linewidth=1.7, label=label)
                if kind == 'validation':
                    selected = next(row for row in epochs if row['epoch'] == history['best_epoch'])
                    ax.scatter([selected['epoch']], [selected['validation']['NDCG@10']],
                               color=MODEL_COLORS[model], marker='*', s=95, zorder=4)
            maximum = max(row['epoch'] for model in MODELS for row in data['logs'][dataset][model]['epochs'])
            ax.set_xlim(.5, maximum+.5)
            if kind == 'training_loss':
                ax.set_ylim(bottom=0)
            else:
                spread = max(all_values)-min(all_values)
                padding = max(.008, spread*.12)
                ax.set_ylim(max(0, min(all_values)-padding), min(1, max(all_values)+padding))
            ax.set_title(short_name(dataset))
            decorate(ax, ylabel)
            ax.legend(frameon=False, loc='best')
        fig.suptitle(title, fontsize=15)
        note = ('星号表示各模型按验证 NDCG@10 选择的最佳轮次。' if kind == 'validation'
                else '不同模型的损失定义不同，不能根据跨模型损失大小判断推荐效果。')
        fig.text(.5, .015, note, ha='center', fontsize=9, color='#444444')
        fig.tight_layout(rect=(0, .06, 1, .92))
        save_figure(plt, fig, name, destination, dpi, produced)


def duration_label(seconds):
    minutes = seconds/60
    return f'{minutes/60:.1f} 小时' if minutes >= 120 else f'{minutes:.1f} 分钟'


def plot_runtime(plt, data, destination, dpi, produced):
    fig, ax = plt.subplots(figsize=(9, 4.7))
    values = []
    for index, model in enumerate(MODELS):
        seconds = [data['run_seconds'][f'{dataset} / {model}'] for dataset in data['datasets']]
        minutes = [value/60 for value in seconds]
        values.extend(minutes)
        bars = ax.bar([x+(index-1)*.25 for x in range(len(seconds))], minutes, width=.23,
                      color=MODEL_COLORS[model], label=model)
        ax.bar_label(bars, labels=[duration_label(value) for value in seconds], padding=5, fontsize=9)
    ax.set_yscale('log')
    ax.set_ylim(min(values)*.55, max(values)*2.8)
    ax.set_xticks(range(len(data['datasets'])), [short_name(d) for d in data['datasets']])
    decorate(ax, '耗时（分钟，对数刻度）', '数据集')
    ax.set_title('各组训练与最终评测的实际耗时')
    ax.legend(frameon=False, ncol=3)
    fig.text(.5, .015, '来自 run_history.json；包含模型运行与最终评测，不含前置数据准备和最终汇总。',
             ha='center', fontsize=9, color='#444444')
    fig.tight_layout(rect=(0, .05, 1, 1))
    save_figure(plt, fig, 'runtime_comparison', destination, dpi, produced)


def plot_diagnostics(plt, data, destination, dpi, produced, skipped):
    missing = [dataset for dataset in data['datasets']
               if any(row['diagnostics'] is None or row['validation_gates'] is None
                      for row in data['logs'][dataset]['FHCL']['epochs'])]
    if missing:
        skipped.append({'figures': ['fhcl_loss_components', 'fhcl_gate_retention'],
                        'reason': 'Missing per-epoch FHCL diagnostics; no values were reconstructed.',
                        'datasets': missing})
        return
    fig, axes = axes_row(plt, len(data['datasets']), 4.8)
    palette = plt.get_cmap('tab10')
    for ax, dataset in zip(axes, data['datasets']):
        history = data['logs'][dataset]['FHCL']
        rows = history['epochs']
        for index, (key, label) in enumerate(LOSS_LABELS.items()):
            values = [finite(row['diagnostics']['weighted_losses_mean'][key], key) for row in rows]
            if any(value < 0 for value in values):
                raise PlotInputError(f'Negative weighted loss: {dataset}/{key}')
            values = [value if value > 0 else math.nan for value in values]
            ax.plot([row['epoch'] for row in rows], values, label=label,
                    color=palette(index), linestyle=('-', '--', '-.', ':')[index % 4], linewidth=1.5)
        ax.set_yscale('log')
        ax.axvline(history['best_epoch'], color='#777777', linestyle=':', linewidth=1)
        ax.set_title(short_name(dataset))
        decorate(ax, '已加权损失分量（对数刻度）')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle('FHCL 每轮损失组成', fontsize=15)
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.5, .045), ncol=4, frameon=False)
    fig.text(.5, .01, '各项已含训练权重；竖虚线为最佳验证轮次；零值在对数轴上留空。',
             ha='center', fontsize=9, color='#444444')
    fig.tight_layout(rect=(0, .17, 1, .92))
    save_figure(plt, fig, 'fhcl_loss_components', destination, dpi, produced)

    fig, axes = plt.subplots(len(data['datasets']), 2, figsize=(12.8, 3.7*len(data['datasets'])), squeeze=False)
    for row_index, dataset in enumerate(data['datasets']):
        history = data['logs'][dataset]['FHCL']
        rows = history['epochs']
        for column, title in enumerate(('训练最后一批随机门控', '逐轮验证确定性门控')):
            ax = axes[row_index, column]
            gate_rows = [row['diagnostics']['last_training_gates'] if column == 0 else row['validation_gates']
                         for row in rows]
            layer_count = len(gate_rows[0])
            if not layer_count or any(len(gates) != layer_count for gates in gate_rows):
                raise PlotInputError(f'Inconsistent gate layer count: {dataset}')
            for layer in range(layer_count):
                fractions = [finite(gates[layer]['sampled_or_eval_nonzero_fraction'], 'gate fraction', probability=True)
                             for gates in gate_rows]
                ax.plot([row['epoch'] for row in rows], fractions, linewidth=1.8,
                        linestyle=('-', '--', '-.', ':')[layer % 4], label=f'第 {layer+1} 层')
            ax.axvline(history['best_epoch'], color='#777777', linestyle=':', linewidth=1,
                       label=f'最佳第 {history["best_epoch"]} 轮')
            ax.set_ylim(-.045, 1.06)
            ax.set_title(f'{short_name(dataset)}  {title}')
            decorate(ax, '非零门控边比例')
            ax.legend(frameon=False, loc='best')
    fig.suptitle('FHCL 门控边保留率', fontsize=15, y=.995)
    fig.text(.5, .012, '训练图使用每轮最后一批记录，非整轮平均；验证图使用每轮评测记录，非最终模型重载后的重复记录。',
             ha='center', fontsize=9, color='#444444')
    fig.tight_layout(rect=(0, .045, 1, .95))
    save_figure(plt, fig, 'fhcl_gate_retention', destination, dpi, produced)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input', type=Path, default=DEFAULT_INPUT, help='Completed experiment directory.')
    parser.add_argument('--output', type=Path, help='Figure directory, default: project figures/. Must be outside the input directory.')
    parser.add_argument('--phase', choices=('dev', 'test'), default='test', help='Phase for metrics comparison; curves always use dev.')
    parser.add_argument('--dpi', type=int, default=200, help='PNG resolution, default 200.')
    parser.add_argument('--overwrite', action='store_true', help='Replace only this script\'s named outputs in the output directory.')
    args = parser.parse_args()
    directory = args.input.expanduser().resolve()
    if not directory.is_dir():
        parser.error(f'Input directory does not exist: {directory}')
    if not 72 <= args.dpi <= 600:
        parser.error('--dpi must be between 72 and 600')
    destination = (args.output or ROOT/'figures').expanduser().resolve()
    if destination == directory or destination.is_relative_to(directory):
        parser.error('Keep figure output outside the original experiment directory.')
    names = ['metrics_comparison', 'validation_curves', 'training_losses', 'runtime_comparison',
             'fhcl_loss_components', 'fhcl_gate_retention']
    expected = [destination/f'{name}.png' for name in names]
    conflicts = [str(path) for path in expected if path.exists()]
    if conflicts and not args.overwrite:
        parser.error('Existing figures are protected. Use a different --output or add --overwrite: '+conflicts[0])
    try:
        data, before = read_inputs(directory, args.phase)
        plt, _, _ = setup_matplotlib()
        destination.mkdir(parents=True, exist_ok=True)
        produced = []
        skipped = []
        plot_metrics(plt, data, destination, args.dpi, produced)
        plot_training(plt, data, destination, args.dpi, produced)
        plot_runtime(plt, data, destination, args.dpi, produced)
        plot_diagnostics(plt, data, destination, args.dpi, produced, skipped)
        if any(sha256(Path(path)) != value for path, value in before.items()):
            raise PlotInputError('An input changed during plotting; rerun after the experiment is stable.')
        print(f'Generated {len(produced)} PNG figures: {destination}')
        print('Read existing results only; no training was performed.')
        for entry in skipped:
            print('Skipped: '+entry['reason'])
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(1, f'Plotting stopped: {exc}\n')


if __name__ == '__main__':
    main()
