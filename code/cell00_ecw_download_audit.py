# Source: Colab notebook used for every result in the manuscript; this file is that cell unchanged
# except that notebook shell commands (lines starting with "!") are commented out.
# Run in Google Colab, in the order of the file numbers. Results go to /content/drive/MyDrive/FedForecastLB.

# Cell 0 — FedForecastLB pilot: mount Drive, fetch ECW-08/09, integrity audit (v1)
import os, json, hashlib, urllib.request
import numpy as np
from google.colab import drive
drive.mount('/content/drive')

ROOT = '/content/drive/MyDrive/FedForecastLB'
DATA = f'{ROOT}/data/ecw'
RES  = f'{ROOT}/results'
os.makedirs(DATA, exist_ok=True); os.makedirs(RES, exist_ok=True)
print('ROOT  :', ROOT)
print('DATA  :', DATA, '| files now:', sorted(os.listdir(DATA)))

FILES = {'ECW_08.npy': (797, 720, 16), 'ECW_09.npy': (1022, 720, 16)}   # shapes per README
URLS  = ['https://media.githubusercontent.com/media/hsy23/ECWDataset/main/{f}',
         'https://github.com/hsy23/ECWDataset/raw/main/{f}']
FEATURES = ['bw_upload','hour','day','week','province','bandwidth_type','nat_type','isp',
            'billing_rule','upbandwidth','upbandwidth_base','cpu_num','memory_size',
            'disk_size','test_sat','loss_sat']

def is_lfs_pointer(p):
    with open(p, 'rb') as fh:
        return fh.read(64).startswith(b'version https://git-lfs')

def fetch(f):
    dst = f'{DATA}/{f}'
    # checkpoint: skip if a real (non-pointer) copy is already on Drive
    if os.path.exists(dst) and os.path.getsize(dst) > 1_000_000 and not is_lfs_pointer(dst):
        print(f'[skip] {f} already on Drive ({os.path.getsize(dst)/1e6:.1f} MB)'); return dst
    for u in URLS:
        url, tmp = u.format(f=f), dst + '.part'
        try:
            print('[get]', url); urllib.request.urlretrieve(url, tmp)
            if is_lfs_pointer(tmp) or os.path.getsize(tmp) < 1_000_000:
                print('   LFS pointer or tiny file -> next URL'); os.remove(tmp); continue
            os.replace(tmp, dst); print(f'   saved {os.path.getsize(dst)/1e6:.1f} MB'); return dst
        except Exception as e:
            print('   failed:', e)
            if os.path.exists(tmp): os.remove(tmp)
    raise RuntimeError(f'Could not download {f}')

audit = {}
for f, expected in FILES.items():
    p = fetch(f)
    try:
        X = np.load(p, allow_pickle=False)          # never unpickle downloaded data
    except ValueError as e:
        raise RuntimeError(f'{f} needs pickle to load; stopping so we can inspect it first: {e}')
    assert X.ndim == 3 and X.shape[2] == 16, f'{f}: unexpected shape {X.shape}'
    y = X[..., 0].astype(np.float64)                 # bw_upload, shape (servers, 720)
    srv_mean = np.nanmean(y, axis=1)
    srv_std  = np.nanstd(y, axis=1)
    peak_ratio = np.nanmax(y, axis=1) / np.maximum(srv_mean, 1e-9)
    rec = {
        'path': p, 'md5': hashlib.md5(open(p, 'rb').read()).hexdigest(),
        'shape': list(X.shape), 'expected_shape': list(expected),
        'shape_matches_readme': list(X.shape) == list(expected), 'dtype': str(X.dtype),
        'nan_total': int(np.isnan(X.astype(np.float64)).sum()),
        'bw_min': float(np.nanmin(y)), 'bw_max': float(np.nanmax(y)),
        'bw_zero_frac': float((y == 0).mean()),
        'servers_constant_bw': int((srv_std < 1e-9).sum()),
        'server_mean_quantiles_5_25_50_75_95': np.nanpercentile(srv_mean, [5,25,50,75,95]).round(4).tolist(),
        'peak_to_mean_median': float(np.nanmedian(peak_ratio)),
        'hour_range': [float(X[...,1].min()), float(X[...,1].max())],
        'day_range':  [float(X[...,2].min()), float(X[...,2].max())],
        'week_range': [float(X[...,3].min()), float(X[...,3].max())],
    }
    audit[f] = rec
    print(f'\n=== {f} ===')
    for k, v in rec.items(): print(f'  {k}: {v}')

out = f'{RES}/cell0_ecw_audit_v1.json'
json.dump(audit, open(out, 'w'), indent=2)
print('\nAudit saved ->', out, '| DATA files:', sorted(os.listdir(DATA)))
