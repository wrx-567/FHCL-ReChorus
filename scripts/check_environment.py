import argparse
import importlib.metadata
import json
import platform
import sys
from pathlib import Path

import torch

parser = argparse.ArgumentParser()
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
args = parser.parse_args()
versions = {name: importlib.metadata.version(name) for name in ['torch', 'numpy', 'pandas', 'scipy', 'scikit-learn', 'tqdm', 'PyYAML']}
state = {'python': sys.version, 'executable': sys.executable, 'platform': platform.platform(), 'requested_device': args.device,
         'cuda_available': torch.cuda.is_available(), 'packages': versions}
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(state, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
print(json.dumps(state, indent=2, ensure_ascii=False))
if args.device == 'cuda' and not torch.cuda.is_available():
    raise SystemExit('CUDA was requested but is unavailable. Install a CUDA-enabled PyTorch build or use --device cpu.')
