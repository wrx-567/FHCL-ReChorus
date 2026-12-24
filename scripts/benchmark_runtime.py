from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


def child(args, root, config):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    sys.path.insert(0, str(root / 'ReChorus/src'))
    from helpers.BaseReader import BaseReader
    from helpers.BaseRunner import BaseRunner
    from utils import utils
    cls = getattr(importlib.import_module('models.general.' + args.model), args.model)
    parser = argparse.ArgumentParser()
    BaseReader.parse_data_args(parser)
    BaseRunner.parse_runner_args(parser)
    cls.parse_model_args(parser)
    settings = parser.parse_args([])
    settings.path = str(root / 'ReChorus/data')
    settings.dataset = args.dataset
    settings.device = torch.device('cpu')
    settings.train = 1
    settings.model_path = ''
    settings.log_file = str(root / 'results/performance/benchmark-only.txt')
    settings.buffer = 0
    settings.emb_size = config['embedding_dimension']
    settings.batch_size = config['batch_size']
    settings.eval_batch_size = config['eval_batch_size']
    settings.num_workers = 0
    settings.num_neg = config['train_negatives']
    settings.lr = config['learning_rate']
    settings.l2 = config['regularization']
    settings.main_metric = 'NDCG@10'
    settings.topk = config['topk']
    settings.metric = config['metrics']
    settings.n_layers = config['graph_layers']
    for name, key in [('n_hyperedges', 'hyperedges'), ('kan_grid', 'fourier_grid'),
                      ('contrastive_weight', 'contrastive_weight'), ('temperature', 'temperature'),
                      ('denoise_threshold', 'edge_keep_threshold'), ('cl_batch_size', 'cl_batch_size'),
                      ('reg_weight', 'regularization')]:
        setattr(settings, name, config[key])
    utils.init_seed(config['seed'])
    torch.set_num_threads(config['threads'])
    setup_started = time.perf_counter()
    corpus = BaseReader(settings)
    model = cls(settings, corpus).to(settings.device)
    data = {phase: cls.Dataset(model, corpus, phase) for phase in ['train', 'dev', 'test']}
    for dataset in data.values():
        dataset.prepare()
    data['train'].actions_before_epoch()
    setup_seconds = time.perf_counter() - setup_started
    runner = BaseRunner(settings)
    optimizer = torch.optim.Adam(model.customize_parameters(), lr=settings.lr, weight_decay=settings.l2)
    loader = iter(DataLoader(data['train'], batch_size=settings.batch_size, shuffle=True,
                             num_workers=0, collate_fn=data['train'].collate_batch))
    model.train()
    step_seconds, losses = [], []
    for index in range(args.steps + 1):
        started = time.perf_counter()
        batch = next(loader)
        items = batch['item_id']
        permutation = torch.argsort(torch.rand(*items.shape), dim=-1)
        batch['item_id'] = items[torch.arange(items.shape[0]).unsqueeze(-1), permutation]
        optimizer.zero_grad()
        out = model(batch)
        prediction = out['prediction']
        restored = torch.zeros_like(prediction)
        restored[torch.arange(items.shape[0]).unsqueeze(-1), permutation] = prediction
        out['prediction'] = restored
        loss = model.loss(out)
        if not torch.isfinite(loss):
            raise RuntimeError('Non-finite benchmark loss')
        loss.backward()
        optimizer.step()
        seconds = time.perf_counter() - started
        losses.append(float(loss.detach()))
        if index:
            step_seconds.append(seconds)
        print(f'{args.dataset} / {args.model}: step {index}, {seconds:.3f}s' +
              (' (warm-up)' if index == 0 else ''), flush=True)
        del out, loss, prediction, restored, batch
    eval_seconds = {}
    for phase in ['dev', 'test']:
        started = time.perf_counter()
        runner.evaluate(data[phase], [10], ['NDCG', 'HR'])
        eval_seconds[phase] = time.perf_counter() - started
    batches = math.ceil(len(data['train']) / settings.batch_size)
    average = statistics.mean(step_seconds)
    per_epoch = average * batches + eval_seconds['dev']
    result = {'dataset': args.dataset, 'model': args.model, 'settings': config,
              'measured_training_steps': len(step_seconds), 'warmup_steps': 1,
              'training_rows': len(data['train']), 'training_batches_per_epoch': batches,
              'step_seconds': step_seconds, 'mean_step_seconds': average,
              'setup_seconds': setup_seconds, 'evaluation_seconds': eval_seconds,
              'estimated_seconds_per_epoch': per_epoch,
              'estimated_30_epoch_seconds': per_epoch * config['epochs'],
              'finite_losses': bool(np.isfinite(losses).all()),
              'note': 'Real forward, loss, backward and Adam steps; short sample, not a converged training result.',
              'finished_utc': datetime.now(timezone.utc).isoformat()}
    args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--child', action='store_true')
    parser.add_argument('--dataset', choices=['Grocery_and_Gourmet_Food', 'MovieLens_1M'])
    parser.add_argument('--model', choices=['FHCL', 'LightGCN', 'BPRMF'])
    parser.add_argument('--steps', type=int, default=3)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('--steps must be positive')
    config = json.loads((root / 'configs/experiment.json').read_text(encoding='utf-8'))
    config.update(config['profiles']['standard'])
    config.pop('profiles')
    for name in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
        os.environ[name] = str(config['threads'])
    os.environ['PYTHONUTF8'] = '1'
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    if args.child:
        if args.dataset is None or args.model is None or args.output is None:
            parser.error('Child benchmark needs dataset, model and output')
        child(args, root, config)
        return
    output = root / 'results/performance/standard_64d_4096'
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for dataset in config['datasets']:
        for model in config['models']:
            if args.dataset and dataset != args.dataset or args.model and model != args.model:
                continue
            destination = output / f'{dataset}__{model}.json'
            subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()), '--child',
                            '--dataset', dataset, '--model', model, '--steps', str(args.steps),
                            '--output', str(destination)], check=True, cwd=root)
            records.append(json.loads(destination.read_text(encoding='utf-8')))
    result = {'configuration': config, 'runs': records,
              'estimated_all_runs_30_epochs_hours': sum(r['estimated_30_epoch_seconds'] for r in records) / 3600,
              'measurement_limitations': 'Short warmed-up samples; excludes repeated negative sampling, garbage collection, checkpoint and final CSV export overhead. Early stopping and other system load change runtime.'}
    (output / 'summary.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({r['dataset'] + '/' + r['model']: round(r['estimated_seconds_per_epoch'], 2) for r in records}, indent=2), flush=True)
    print('ESTIMATED_30_EPOCH_HOURS', result['estimated_all_runs_30_epochs_hours'], flush=True)


if __name__ == '__main__':
    main()
