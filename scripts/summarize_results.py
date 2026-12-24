import argparse
import ast
import csv
import hashlib
import json
import math
import re
from pathlib import Path

import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
records = []
recommendation_checks = []
for log in sorted((args.output / 'log').glob('*/*.txt')):
    content = log.read_text(encoding='utf-8')
    for phase, pattern in [('dev', r'Dev  After Training: \(([^)]+)\)'), ('test', r'Test After Training: \(([^)]+)\)')]:
        matches = re.findall(pattern, content)
        if not matches or ' END: ' not in content:
            raise RuntimeError(f'Incomplete run: {log}')
        values = {metric: float(number) for metric, number in re.findall(r'([A-Z]+@\d+):([0-9.eE+-]+)', matches[-1])}
        if len(values) != 6 or not all(math.isfinite(v) and 0 <= v <= 1 for v in values.values()):
            raise RuntimeError(f'Invalid metrics in {log}')
        records.append(dict(dataset=log.parent.name, model=log.stem, phase=phase, **values))
    for phase in ['dev', 'test']:
        recommendations = log.parent / log.stem / f'rec-{log.stem}-{phase}.csv'
        if not recommendations.exists():
            raise RuntimeError(f'Missing recommendation output: {recommendations}')
        temporary = recommendations.with_suffix('.csv.tmp')
        count = 0
        truth = pd.read_csv(ROOT / 'ReChorus/data' / log.parent.name / f'{phase}.csv', sep='\t', usecols=['user_id', 'item_id', 'time'])
        truth = truth.sort_values(['user_id', 'time'])
        truth_rows = list(truth[['user_id', 'item_id']].itertuples(index=False, name=None))
        ranks = []
        with recommendations.open('r', encoding='utf-8', newline='') as source, temporary.open('w', encoding='utf-8', newline='') as target:
            reader = csv.DictReader(source, delimiter='\t')
            writer = csv.DictWriter(target, fieldnames=reader.fieldnames, delimiter='\t')
            writer.writeheader()
            for row in reader:
                for column in ['rec_items', 'rec_predictions']:
                    text = re.sub(r'np\.(?:int\d+|float\d+)\(([^()]*)\)', r'\1', row[column])
                    values_list = ast.literal_eval(text)
                    if len(values_list) != 100 or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in values_list):
                        raise RuntimeError(f'Invalid recommendation list: {recommendations}, row {count}')
                    row[column] = json.dumps(values_list)
                expected_user, expected_item = truth_rows[count]
                if int(row['user_id']) != expected_user:
                    raise RuntimeError(f'User order mismatch in {recommendations}: row {count}')
                rec_items, rec_scores = json.loads(row['rec_items']), json.loads(row['rec_predictions'])
                target_position = rec_items.index(int(expected_item))
                target_score = rec_scores[target_position]
                ranks.append(sum(value >= target_score for value in rec_scores))
                writer.writerow(row)
                count += 1
        expected = sum(1 for _ in (ROOT / 'ReChorus/data' / log.parent.name / f'{phase}.csv').open('r', encoding='utf-8')) - 1
        if count != expected:
            raise RuntimeError(f'Wrong recommendation row count in {recommendations}: {count} vs {expected}')
        temporary.replace(recommendations)
        recomputed = {}
        for k in [10, 20, 50]:
            rank_array = np.asarray(ranks)
            recomputed[f'HR@{k}'] = float((rank_array <= k).mean())
            recomputed[f'NDCG@{k}'] = float(((rank_array <= k) / np.log2(rank_array + 1)).mean())
        logged = next(record for record in records if record['dataset'] == log.parent.name and record['model'] == log.stem and record['phase'] == phase)
        for metric, value in recomputed.items():
            if abs(value - logged[metric]) > .000051:
                raise RuntimeError(f'Independent metric check failed: {recommendations} {metric}: {value} vs {logged[metric]}')
        recommendation_checks.append({'dataset': log.parent.name, 'model': log.stem, 'phase': phase,
                                      'rows': count, 'candidates_per_row': 100, 'recomputed_metrics_match_log': True})
if not records:
    raise RuntimeError('No completed runs were found.')
pd.DataFrame(records).to_csv(args.output / 'metrics.csv', index=False, encoding='utf-8-sig')
source_files = [ROOT / 'run_experiments.py', ROOT / 'configs/experiment.json', ROOT / 'requirements.txt', ROOT / 'README.md',
                *sorted((ROOT / 'scripts').glob('*.py')), *sorted((ROOT / 'tests').glob('*.py')),
                *sorted((ROOT / 'ReChorus/src').rglob('*.py'))]
source_hashes = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in source_files}
(args.output / 'source_sha256.json').write_text(json.dumps(source_hashes, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
integrity = {'completed_model_dataset_pairs': len(records) // 2,
             'recommendation_files': recommendation_checks}
(args.output / 'verification.json').write_text(json.dumps(integrity, indent=2) + '\n', encoding='utf-8')
print(pd.DataFrame(records).to_string(index=False))
print(json.dumps(integrity, indent=2))
