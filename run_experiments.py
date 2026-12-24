from __future__ import annotations

import argparse
import json
import hashlib
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / 'ReChorus/src'


def run(label, command, cwd, output_dir):
    print(f'\n[{label}] {subprocess.list2cmdline(command)}', flush=True)
    started = datetime.now(timezone.utc).isoformat()
    result = subprocess.run(command, cwd=cwd, check=False)
    entry = {'step': label, 'command': command, 'cwd': str(cwd), 'return_code': result.returncode,
             'started_utc': started, 'finished_utc': datetime.now(timezone.utc).isoformat()}
    path = output_dir / 'run_history.json'
    history = json.loads(path.read_text(encoding='utf-8')) if path.exists() else []
    history.append(entry)
    path.write_text(json.dumps(history, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    if result.returncode:
        raise SystemExit(f'Step failed ({result.returncode}): {label}; see the console and results log.')



def file_sha256(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def experiment_identity(root, dataset, model, config, command):
    source_paths = [root / 'run_experiments.py', root / 'configs/experiment.json',
                    *sorted((root / 'ReChorus/src').rglob('*.py'))]
    files = {path.relative_to(root).as_posix(): file_sha256(path) for path in source_paths}
    files.update({path.relative_to(root).as_posix(): file_sha256(path)
                  for path in sorted((root / 'ReChorus/data' / dataset).glob('*.csv'))})
    specification = dict(dataset=dataset, model=model, configuration=config, command=command, files=files)
    return hashlib.sha256(json.dumps(specification, sort_keys=True).encode('utf-8')).hexdigest()


def receipt_matches(prior, identity, command, checkpoint, log):
    return (prior.get('identity') == identity and prior.get('command') == command
            and checkpoint.is_file() and log.is_file()
            and prior.get('checkpoint_sha256') == file_sha256(checkpoint)
            and prior.get('log_sha256') == file_sha256(log)
            and ' END: ' in log.read_text(encoding='utf-8'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', choices=['cpu_check', 'standard'], default='standard')
    parser.add_argument('--dataset', choices=['Grocery_and_Gourmet_Food', 'MovieLens_1M'])
    parser.add_argument('--model', choices=['FHCL', 'LightGCN', 'BPRMF'])
    parser.add_argument('--seed', type=int)
    parser.add_argument('--run-tag', default=None, help='Separate output namespace for a new source/config revision.')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--resume', action='store_true', help='Skip completed runs with exactly matching command lines.')
    args = parser.parse_args()
    config = json.loads((ROOT / 'configs/experiment.json').read_text(encoding='utf-8'))
    config.update(config['profiles'][args.profile])
    config.pop('profiles')
    if args.seed is not None:
        config['seed'] = args.seed
    config.update(profile=args.profile, device=args.device)
    os.environ['OMP_NUM_THREADS'] = str(config['threads'])
    os.environ['MKL_NUM_THREADS'] = str(config['threads'])
    os.environ['PYTHONUTF8'] = '1'
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    run_tag = args.run_tag or config['implementation_version']
    if Path(run_tag).name != run_tag or run_tag in ['', '.', '..']:
        parser.error('--run-tag must be a single directory name')
    output = ROOT / 'results' / run_tag / args.profile / f'seed_{config["seed"]}' / 'full'
    output.mkdir(parents=True, exist_ok=True)
    configuration_path = output / 'configuration.json'
    if configuration_path.exists() and json.loads(configuration_path.read_text(encoding='utf-8')) != config:
        raise SystemExit('This output directory belongs to a different configuration; use a new --run-tag.')
    configuration_path.write_text(json.dumps(config, indent=2) + '\n', encoding='utf-8')
    run('1. environment', [sys.executable, '-B', str(ROOT / 'scripts/check_environment.py'),
                          '--output', str(output / 'environment.json'), '--device', args.device], ROOT, output)
    run('2. model correctness checks', [sys.executable, '-B', '-m', 'unittest', 'discover', '-s', 'tests', '-v'], ROOT, output)
    run('3. prepare MovieLens-1M', [sys.executable, '-B', str(ROOT / 'scripts/prepare_movielens.py'), '--root', str(ROOT)], ROOT, output)
    
    cache = ROOT / 'ReChorus/data/MovieLens_1M/BaseReader.pkl'
    if cache.exists():
        cache.unlink()
    common = ['--gpu', '0' if args.device == 'cuda' else '', '--random_seed', str(config['seed']),
              '--emb_size', str(config['embedding_dimension']), '--epoch', str(config['epochs']),
              '--early_stop', str(config['early_stop']), '--batch_size', str(config['batch_size']),
              '--eval_batch_size', str(config['eval_batch_size']), '--num_workers', str(config['num_workers']),
              '--num_neg', str(config['train_negatives']), '--topk', config['topk'], '--metric', config['metrics'],
              '--main_metric', 'NDCG@10', '--save_final_results', '1', '--lr', str(config['learning_rate']),
              '--l2', str(config['regularization']), '--buffer', '1']
    models = [
        ('FHCL', ['--n_layers', str(config['graph_layers']), '--n_hyperedges', str(config['hyperedges']),
                  '--kan_grid', str(config['fourier_grid']), '--contrastive_weight', str(config['contrastive_weight']),
                  '--temperature', str(config['temperature']), '--denoise_threshold', str(config['edge_keep_threshold']),
                  '--cl_batch_size', str(config['cl_batch_size']), '--reg_weight', str(config['regularization']),
                  '--vgae_weight', str(config['reconstruction_weight']), '--kl_weight', str(config['kl_weight']),
                  '--denoise_weight', str(config['denoise_weight']), '--denoise_eval_mode', config['denoise_eval_mode']]),
        ('LightGCN', ['--n_layers', str(config['graph_layers'])]), ('BPRMF', [])]
    for dataset in config['datasets']:
        if args.dataset and dataset != args.dataset:
            continue
        for model, extra in models:
            if args.model and model != args.model:
                continue
            log = output / 'log' / dataset / f'{model}.txt'
            checkpoint = output / 'checkpoints' / dataset / f'{model}.pt'
            command = [sys.executable, '-B', 'main.py', '--model_name', model, '--dataset', dataset,
                       '--path', '../data', '--log_file', log.as_posix(), '--model_path', checkpoint.as_posix(), *common, *extra]
            if model == 'FHCL':
                command[command.index('--l2') + 1] = '0'
            receipt = output / f'{dataset}__{model}.json'
            identity = experiment_identity(ROOT, dataset, model, config, command)
            if args.resume and receipt.exists():
                prior = json.loads(receipt.read_text(encoding='utf-8'))
                if receipt_matches(prior, identity, command, checkpoint, log):
                    print(f'Skip completed run: {dataset} / {model}', flush=True)
                    continue
            if receipt.exists() or checkpoint.exists() or log.exists():
                raise SystemExit('Existing output cannot be safely reused. Preserve it and use a new --run-tag.')
            run(f'{dataset} / {model}', command, SRC, output)
            receipt.write_text(json.dumps({'command': command, 'identity': identity, 'checkpoint_sha256': file_sha256(checkpoint),
                                           'log_sha256': file_sha256(log), 'finished_utc': datetime.now(timezone.utc).isoformat()}, indent=2, ensure_ascii=False), encoding='utf-8')
    run('summarize and verify', [sys.executable, '-B', str(ROOT / 'scripts/summarize_results.py'), '--output', str(output)], ROOT, output)
    print(f'\nFinished. Results: {output}', flush=True)


if __name__ == '__main__':
    main()
