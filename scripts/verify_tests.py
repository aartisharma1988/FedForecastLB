"""Recompute the pre-registered confirmatory tests (C1, C2, C3a, C3b, C5) and the p95/p99/mean latency tables
from the per-seed simulator outputs in results/ecw09 and results/bitbrains, and compare them with the values the
Colab cells saved in results/summaries. Runs on any machine with numpy and scipy; no GPU or Drive needed.

Usage:  python scripts/verify_tests.py
"""
import json
import os

import numpy as np
from scipy.stats import t as tdist, ttest_1samp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEEDS = range(5)
DATASETS = {
    'ECW-09': ('results/ecw09', 'results/summaries/cell13_confirm_regimes_ecw09_v1.json'),
    'Bitbrains': ('results/bitbrains', 'results/summaries/cell17_confirm_regimes_bitbrains_v1.json'),
}
TESTS = {  # name: (regime, variant expected to be worse, variant expected to be better)
    'C1': ('P', 'fedavg_ft_mse', 'reactive_last_hour'),
    'C2': ('Q', 'fedavg_ft_pin90', 'fedavg_ft_mse'),
    'C3b': ('Q', 'reactive_last_hour', 'fedavg_ft_mse'),
    'C5': ('P', 'reactive_last_hour', 'fedavg_ft_mse_rc1'),
}


def load(ds_dir):
    return [json.load(open(os.path.join(ROOT, ds_dir, f'sim_s{s}.json'))) for s in SEEDS]


def directional(R, reg, worse, better):
    d = np.array([r[reg][worse]['p95'] - r[reg][better]['p95'] for r in R])
    half = tdist.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    p = float(ttest_1samp(d, 0.0, alternative='greater').pvalue)
    return d, d.mean(), (d.mean() - half, d.mean() + half), p


def holm(pvals):
    order = sorted(pvals, key=pvals.get)
    out, running = {}, 0.0
    for rank, k in enumerate(order):
        running = max(running, min(1.0, (len(order) - rank) * pvals[k]))
        out[k] = running
    return out


for name, (ds_dir, summary_path) in DATASETS.items():
    R = load(ds_dir)
    saved = json.load(open(os.path.join(ROOT, summary_path)))['tests']
    print(f'\n=== {name} (5 seeds, rho = 0.9) ===')
    for reg in 'PQ':
        print(f'Regime {reg}: variant                  p95 mean    p99 mean   mean latency')
        for v in R[0][reg]:
            p95 = np.mean([r[reg][v]['p95'] for r in R]); p99 = np.mean([r[reg][v]['p99'] for r in R])
            mu = np.mean([r[reg][v]['mean'] for r in R])
            print(f'          {v:24s} {p95:10.1f} {p99:11.1f} {mu:12.1f}')
    res = {k: directional(R, *v) for k, v in TESTS.items()}
    ph = holm({k: v[3] for k, v in res.items()})
    print('Test  mean diff (s)   95% CI                 p one-sided   p Holm   pass   matches saved')
    for k, (d, m, ci, p) in res.items():
        ok = np.isclose(m, saved[k]['mean']) and np.isclose(ph[k], saved[k]['p_holm'])
        print(f'{k:4s} {m:12.1f}   [{ci[0]:9.1f}, {ci[1]:9.1f}]   {p:10.4f}   {ph[k]:.4f}   {"PASS" if ph[k] < 0.05 else "FAIL"}   {ok}')
    head = np.array([(r['Q']['reactive_last_hour']['p95'] - r['Q']['oracle']['p95']) / r['Q']['reactive_last_hour']['p95'] for r in R])
    print(f'C3a  oracle headroom {head.mean() * 100:.2f}% (per seed {np.round(head * 100, 2).tolist()}) '
          f'-> {"PASS" if head.mean() < 0.05 else "FAIL"}; matches saved: {np.isclose(head.mean(), saved["C3a"]["mean"])}')
