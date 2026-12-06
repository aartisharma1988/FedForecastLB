# Source: Colab notebook used for every result in the manuscript; this file is that cell unchanged
# except that notebook shell commands (lines starting with "!") are commented out.
# Run in Google Colab, in the order of the file numbers. Results go to /content/drive/MyDrive/FedForecastLB.

# Cell 15 (v2) — FedForecastLB v3.4 CONFIRMATION 2: confirm both targets are CPU (MHz, %), use target 0; preprocess Bitbrains; NO training
import os, json, numpy as np
from google.colab import drive
drive.mount('/content/drive')
from datasets import load_from_disk

ROOT = '/content/drive/MyDrive/FedForecastLB'; RES = f'{ROOT}/results'
DATA = f'{ROOT}/data/bitbrains'; SRC = f'{DATA}/bitbrains_fast_storage/5T'
OUT_NPY, OUT_IDS = f'{DATA}/bitbrains_cpu_hourly_720_v2.npy', f'{DATA}/bitbrains_cpu_hourly_720_ids_v2.json'
OUT_J = f'{RES}/cell15_bitbrains_preprocess_v2.json'
assert os.path.isdir(SRC), f'missing {SRC} (run Cell 14 first)'

if os.path.exists(OUT_NPY) and os.path.exists(OUT_J):
    rep = json.load(open(OUT_J)); print('[resume] already preprocessed:', {k: rep[k] for k in ('cpu_target_index', 'ratio_cv_target0_over_target1', 'n_included')})
else:
    ds = load_from_disk(SRC)
    T = np.stack([np.asarray(x, dtype=np.float64) for x in ds['target']])          # (N, 2, 8640)
    ids = list(ds['item_id']); N, NV, L = T.shape; assert (NV, L) == (2, 8640), T.shape

    # confirming check (v3.4): per-VM ratio target0 / target1 nearly constant (CPU MHz = CPU % x capacity / 100)
    cvs, caps = [], []
    for i in range(N):
        a, b = T[i, 0], T[i, 1]; ok = ~np.isnan(a) & ~np.isnan(b) & (a > 0) & (b > 0)
        if ok.sum() >= 100:
            r = a[ok] / b[ok]; cvs.append(r.std() / r.mean()); caps.append(100 * np.median(r))
    med_cv = float(np.median(cvs))
    print(f'Per-VM CV of target0/target1: median {med_cv:.4f} over {len(cvs)} VMs | implied capacity (MHz) quantiles 5/50/95: '
          f'{np.percentile(caps, [5, 50, 95]).round(0).tolist()}')
    assert med_cv < 0.05, f'target0/target1 ratio is not constant (median CV {med_cv:.4f}) — STOP, paste output'
    cpu = 0
    print('Confirmed: both targets are CPU usage (MHz and %). Using target 0 (CPU usage, MHz).')

    # hourly aggregation: 720 blocks of 12 from the series start; hour missing only if all 12 points missing (v3.3)
    X = T[:, cpu, :].reshape(N, 720, 12)
    with np.errstate(invalid='ignore'):
        H = np.where(np.isnan(X).all(2), np.nan, np.nanmean(X, axis=2))
    TR = 504
    miss = np.isnan(H).any(1)
    keep = (~miss) & (np.nanmax(H[:, :TR], 1) > 0) & (np.nanstd(H[:, :TR], 1) > 0)
    print(f'Included VMs: {int(keep.sum())} of {N} (excluded: missing hours {int(miss.sum())}, zero/constant training period {int(((~miss) & ~keep).sum())})')
    assert keep.sum() >= 50, 'fewer than 50 VMs pass the locked rules — STOP, paste output'
    Hk = H[keep]; ids_k = [i for i, k in zip(ids, keep) if k]
    lo, hi = Hk.min(), Hk.max(); Hs = ((Hk - lo) / (hi - lo)).astype(np.float32)   # global min-max (v3.2 rule 5)
    np.save(OUT_NPY, Hs); json.dump(ids_k, open(OUT_IDS, 'w'))
    srv_mean = Hs[:, :TR].mean(1); peak = Hs.max(1) / np.maximum(Hs.mean(1), 1e-12)
    prof = Hs[:, :TR].reshape(-1, TR // 24, 24).mean(1); pz = (prof - prof.mean(1, keepdims=True)) / (prof.std(1, keepdims=True) + 1e-12)
    g = pz.mean(0); g = (g - g.mean()) / (g.std() + 1e-12); corr_glob = (pz * g).mean(1)
    rep = {'cpu_target_index': cpu, 'ratio_cv_target0_over_target1': med_cv, 'n_vms': N, 'n_included': int(keep.sum()),
           'global_min': float(lo), 'global_max': float(hi), 'start': str(ds[0]['start']),
           'server_mean_quantiles_5_25_50_75_95': np.percentile(srv_mean, [5, 25, 50, 75, 95]).round(5).tolist(),
           'peak_to_mean_median': float(np.median(peak)), 'daily_profile_corr_to_global_median': float(np.median(corr_glob))}
    json.dump(rep, open(OUT_J, 'w'), indent=2)
    print('Server-mean quantiles (scaled):', rep['server_mean_quantiles_5_25_50_75_95'])
    print('Median peak-to-mean:', round(rep['peak_to_mean_median'], 2), '| median daily-profile corr to global:', round(rep['daily_profile_corr_to_global_median'], 3))
    print('Saved ->', OUT_NPY, f'shape {Hs.shape}', '|', OUT_J)
