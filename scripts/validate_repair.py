from __future__ import annotations

import os
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
os.environ['PYTHONUTF8'] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'

import argparse
import gc
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def child(args):
    import torch
    from torch.utils.data import DataLoader
    sys.path.insert(0, str(ROOT / 'ReChorus/src'))
    from helpers.BaseReader import BaseReader
    from models.general.FHCL import FHCL
    from utils import utils
    config = json.loads((ROOT / 'configs/experiment.json').read_text(encoding='utf-8'))
    config.update(config['profiles']['standard'])
    config.pop('profiles')
    parser = argparse.ArgumentParser()
    BaseReader.parse_data_args(parser)
    FHCL.parse_model_args(parser)
    a = parser.parse_args([])
    a.path, a.dataset, a.buffer, a.device = str(ROOT/'ReChorus/data'), args.dataset, 0, torch.device('cpu')
    a.emb_size, a.n_layers, a.n_hyperedges = config['embedding_dimension'], config['graph_layers'], config['hyperedges']
    a.vgae_weight, a.kl_weight = config['reconstruction_weight'], config['kl_weight']
    a.denoise_weight, a.denoise_eval_mode = config['denoise_weight'], config['denoise_eval_mode']
    a.contrastive_weight, a.reg_weight = config['contrastive_weight'], config['regularization']
    a.cl_batch_size, a.num_neg = config['cl_batch_size'], config['train_negatives']
    utils.init_seed(config['seed'])
    torch.set_num_threads(config['threads'])
    corpus = BaseReader(a)
    model = FHCL(a, corpus)
    training = model.Dataset(model, corpus, 'train')
    training.actions_before_epoch()
    loader = DataLoader(training, batch_size=config['batch_size'], shuffle=True, num_workers=0, collate_fn=training.collate_batch)
    optimizer = torch.optim.Adam(model.customize_parameters(), lr=config['learning_rate'], weight_decay=config['regularization'])

    def validate():
        model.eval()
        validation = model.Dataset(model, corpus, 'dev')
        rank_list = []
        with torch.no_grad():
            for feed in DataLoader(validation, batch_size=config['eval_batch_size'], num_workers=0, collate_fn=validation.collate_batch):
                prediction = model(feed)['prediction']
                rank_list.append((prediction >= prediction[:, :1]).sum(1))
        rank = torch.cat(rank_list).float()
        return {'NDCG@10': ((rank <= 10)/torch.log2(rank+1)).mean().item(),
                'HR@10': (rank <= 10).float().mean().item(), 'rows': len(rank), 'gates': model._gate_diagnostics}

    before = validate()
    model.train()
    steps = []
    first_gradients = None
    for index, feed in enumerate(loader):
        if index >= args.steps:
            break
        started = time.perf_counter()
        items = feed['item_id']
        permutation = torch.argsort(torch.rand(*items.shape), dim=-1)
        feed['item_id'] = items[torch.arange(items.shape[0]).unsqueeze(-1), permutation]
        optimizer.zero_grad()
        out = model(feed)
        score = out['prediction']
        restored = torch.zeros_like(score)
        restored[torch.arange(items.shape[0]).unsqueeze(-1), permutation] = score
        out['prediction'] = restored
        components = model.loss_components(out)
        if index == 0:
            selected = [model.user_embedding.weight, model.fourier[0].weight_cos]
            first_gradients = {}
            for name, term in components.items():
                gradients = torch.autograd.grad(term, selected, allow_unused=True, retain_graph=True)
                first_gradients[name] = {key: g.norm().item() if g is not None else None
                                          for key, g in zip(['user_embedding', 'fourier_cosine'], gradients)}
            del gradients
        loss = model.loss(out)
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite repaired loss')
        loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
            raise RuntimeError('Nonfinite repaired gradients')
        optimizer.step()
        record = {'step': index+1, 'loss': loss.item(), 'weighted_components': {name:value.detach().item() for name,value in components.items()},
                  'seconds': time.perf_counter()-started, 'training_gates': list(model._gate_diagnostics)}
        steps.append(record)
        print(args.dataset, 'step', index+1, 'loss', record['loss'], 'seconds', round(record['seconds'],2), flush=True)
        del loss, components, out, score, restored
        gc.collect()
    training_diagnostics = model.training_diagnostics()
    after = validate()
    result = {'dataset': args.dataset, 'steps': steps, 'config': config, 'validation_before': before,
              'validation_after': after, 'first_step_gradient_norms': first_gradients,
              'training_diagnostics': training_diagnostics,
              'optimizer_weight_decay': [group['weight_decay'] for group in optimizer.param_groups],
              'note': 'Only a bounded pipeline/gradient check from scratch, not a converged performance claim. Test set not evaluated.',
              'finished_utc': datetime.now(timezone.utc).isoformat()}
    args.output.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['Grocery_and_Gourmet_Food','MovieLens_1M'])
    parser.add_argument('--steps',type=int,default=8)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if args.steps<1:
        parser.error('--steps must be positive')
    if args.dataset:
        child(args)
        return
    destination=ROOT/'results/fhcl_v2/short_validation'/datetime.now().strftime('%Y%m%d_%H%M%S')
    destination.mkdir(parents=True,exist_ok=False)
    protected = [*sorted((ROOT/'ReChorus/data').rglob('*.csv')),
                 *[p for p in (ROOT/'results/standard').rglob('*') if p.is_file()]]
    original = {str(p):sha(p) for p in protected}
    for dataset in ['Grocery_and_Gourmet_Food','MovieLens_1M']:
        subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'--dataset',dataset,'--steps',str(args.steps),
                        '--output',str(destination/(dataset+'.json'))],check=True,cwd=ROOT)
    integrity={'all_prior_standard_results_and_dataset_files_unchanged': all(sha(Path(p))==value for p,value in original.items()),
               'checked_file_count':len(original)}
    (destination/'integrity.json').write_text(json.dumps(integrity,indent=2)+'\n',encoding='utf-8')
    if not integrity['all_prior_standard_results_and_dataset_files_unchanged']:
        raise RuntimeError('Prior artifact integrity check failed')
    print('BOUNDED_VALIDATION_COMPLETE',destination,flush=True)


if __name__=='__main__':
    main()
