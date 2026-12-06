# Source: Colab notebook used for every result in the manuscript; this file is that cell unchanged
# except that notebook shell commands (lines starting with "!") are commented out.
# Run in Google Colab, in the order of the file numbers. Results go to /content/drive/MyDrive/FedForecastLB.

# Cell 14 — FedForecastLB v3.2 CONFIRMATION 2 prep: download Bitbrains fastStorage (GIFT-Eval copy) and audit STRUCTURE ONLY (v1)
# Colab shell command (run in a notebook cell):
# !pip -q install -U datasets huggingface_hub
import os, json, numpy as np
from google.colab import drive
drive.mount('/content/drive')
from huggingface_hub import list_repo_files, snapshot_download
from datasets import load_from_disk

ROOT = '/content/drive/MyDrive/FedForecastLB'; RES = f'{ROOT}/results'
DATA = f'{ROOT}/data/bitbrains'; os.makedirs(DATA, exist_ok=True)
OUT = f'{RES}/cell14_bitbrains_structure_audit_v1.json'

REPO = 'Salesforce/GiftEval'
files = [f for f in list_repo_files(REPO, repo_type='dataset') if f.startswith('bitbrains_fast_storage/')]
print(f'{len(files)} files in {REPO}/bitbrains_fast_storage:'); [print('  ', f) for f in files]
assert files, 'No bitbrains_fast_storage files found in the GIFT-Eval repo: paste this output and stop'
snapshot_download(REPO, repo_type='dataset', allow_patterns=['bitbrains_fast_storage/*'], local_dir=DATA)   # skips files already present

base = f'{DATA}/bitbrains_fast_storage'; audit = {'repo': REPO, 'files': files, 'subsets': {}}
for sub in sorted(d for d in os.listdir(base) if os.path.isdir(f'{base}/{d}')):
    ds = load_from_disk(f'{base}/{sub}')
    first = ds[0]
    tgt_shapes = [np.asarray(x).shape for x in ds['target']]
    lens = np.array([s[-1] for s in tgt_shapes]); nvar = sorted({(s[0] if len(s) == 2 else 1) for s in tgt_shapes})
    n_nan = int(sum(np.isnan(np.asarray(x, dtype=float)).sum() for x in ds['target']))
    rec = {'n_series': len(ds), 'fields': list(ds.column_names), 'freq': str(first.get('freq')),
           'start_example': str(first.get('start')), 'n_variates': nvar,
           'length_min_median_max': [int(lens.min()), int(np.median(lens)), int(lens.max())], 'total_missing_values': n_nan,
           'other_fields_example': {k: str(v)[:120] for k, v in first.items() if k != 'target'}}
    audit['subsets'][sub] = rec
    print(f'\n=== subset {sub} ==='); [print(f'  {k}: {v}') for k, v in rec.items()]

json.dump(audit, open(OUT, 'w'), indent=2); print('\nStructure audit saved ->', OUT)
