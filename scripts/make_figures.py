"""Regenerate the result figures of the manuscript (Figs. 3-10) from the files in results/.
Figs. 1 and 2 are schematics and are provided as PNG files in figures/.

Usage:  python scripts/make_figures.py            (writes figures/regenerated/*.png)
Needs:  numpy, scipy, matplotlib
"""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t as tdist

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'figures', 'regenerated'); os.makedirs(OUT, exist_ok=True)
S = os.path.join(ROOT, 'results', 'summaries')
J = lambda f: json.load(open(os.path.join(S, f)))
plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'legend.fontsize': 7, 'axes.spines.top': False, 'axes.spines.right': False,
                     'savefig.dpi': 400, 'savefig.bbox': 'tight', 'axes.titlelocation': 'left'})

DS = {'ecw': ('ECW-09', 'ecw09', 'cell12_confirm_forecasters_ecw09_v1.json', 'cell13_confirm_regimes_ecw09_v1.json'),
      'bb': ('Bitbrains', 'bitbrains', 'cell16_confirm_forecasters_bitbrains_v1.json', 'cell17_confirm_regimes_bitbrains_v1.json')}
COL = {'reactive_last_hour': '#4d4d4d', 'last_value': '#4d4d4d', 'seasonal_naive_24h': '#a6a6a6', 'fedavg_ft_mse': '#0072B2',
       'fedavg_ft_mse_rc1': '#009E73', 'rc1': '#009E73', 'fedavg_ft_pin90': '#E69F00', 'central': '#CC79A7',
       'oracle': '#000000', 'queue_only': '#CC79A7'}
LAB = {'reactive_last_hour': 'Reactive', 'last_value': 'Reactive', 'seasonal_naive_24h': 'Seasonal-naive',
       'fedavg_ft_mse': 'FedAvg+FT (MSE)', 'fedavg_ft_mse_rc1': 'FedAvg+FT+rc1', 'rc1': 'FedAvg+FT+rc1',
       'fedavg_ft_pin90': 'FedAvg+FT (pinball)', 'central': 'Centralized', 'oracle': 'Oracle', 'queue_only': 'Queue-only'}
MK = {'reactive_last_hour': 's', 'seasonal_naive_24h': 'v', 'fedavg_ft_mse': 'o', 'fedavg_ft_mse_rc1': 'D',
      'fedavg_ft_pin90': '^', 'oracle': '*'}


def letter(ax, s):
    ax.text(-0.12, 1.06, s, transform=ax.transAxes, fontweight='bold', fontsize=9, va='bottom')


def save(fig, name):
    fig.savefig(os.path.join(OUT, name)); plt.close(fig); print('wrote', name)


def load_fc(sub, s):
    z = dict(np.load(os.path.join(ROOT, 'results', sub, f'forecasts_s{s}.npz')))
    f, y = z['fedavg_ft_mse'], z['y_true']
    rc = f.copy(); rc[:, 1:] = f[:, 1:] + (y[:, :-1] - f[:, :-1])       # rc1, eq. (7)
    z['rc1'] = rc
    return z


fc = {k: [load_fc(v[1], s) for s in range(5)] for k, v in DS.items()}
sim = {k: [json.load(open(os.path.join(ROOT, 'results', v[1], f'sim_s{s}.json'))) for s in range(5)] for k, v in DS.items()}
fcj = {k: J(v[2]) for k, v in DS.items()}
rgj = {k: J(v[3]) for k, v in DS.items()}
mae = {k: {f: np.mean([x['median_mae'] for x in fcj[k]['forecasters'][f]]) for f in fcj[k]['forecasters']} for k in DS}

# ---------------- Fig. 3: example traces
fig, axs = plt.subplots(2, 1, figsize=(7.2, 4.4))
for r, k in enumerate(DS):
    z = fc[k][0]; y = z['y_true']; mu = y.mean(1)
    e = y - z['fedavg_ft_mse']; o = e.mean(1) ** 2 / (e ** 2).mean(1)
    lo, hi = np.quantile(mu, [.25, .75]); cand = np.where((mu >= lo) & (mu <= hi))[0]
    i = int(cand[np.argmin(np.abs(o[cand] - np.quantile(o[cand], .75)))]); sc = z['y_train_max'][i]
    ax = axs[r]; h = np.arange(144)
    ax.plot(h, y[i] / sc, color='black', lw=1.4, label='Actual load', zorder=5)
    for f in ['last_value', 'fedavg_ft_mse', 'rc1', 'fedavg_ft_pin90']:
        ax.plot(h, z[f][i] / sc, color=COL[f], lw=.9, ls='--' if f == 'rc1' else '-', label=LAB[f])
    ax.set_xlim(0, 143); ax.set_xticks(range(0, 145, 24)); ax.set_ylabel('Load / training max')
    ax.set_title(f'{DS[k][0]}, one server of seed 0 over the six test days'); letter(ax, 'ab'[r])
axs[1].set_xlabel('Test hour')
fig.legend(*axs[0].get_legend_handles_labels(), loc='lower center', ncol=5, frameon=False, bbox_to_anchor=(.5, -.01))
fig.tight_layout(rect=(0, .05, 1, 1)); save(fig, 'Fig03_traces.png')

# ---------------- Fig. 4: per-server error distributions
ks = ['last_value', 'seasonal_naive_24h', 'fedavg_ft_mse', 'rc1', 'fedavg_ft_pin90', 'central']
fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.8))
for c, k in enumerate(DS):
    m_ = [np.concatenate([np.abs(z[f] - z['y_true']).mean(1) for z in fc[k]]) for f in ks]
    off = [np.concatenate([(z['y_true'] - z[f]).mean(1) / z['y_train_max'] for z in fc[k]]) * 100 for f in ks]
    for r, (data, yl) in enumerate([(m_, 'Per-server MAE'), (off, 'Mean error / training max (%)')]):
        ax = axs[r, c]
        bp = ax.boxplot(data, whis=(5, 95), showfliers=False, patch_artist=True, widths=.6, medianprops=dict(color='black'))
        for p_, f in zip(bp['boxes'], ks): p_.set_facecolor(COL[f]); p_.set_alpha(.75)
        ax.set_xticks(range(1, 7)); ax.set_xticklabels(['Reactive', 'Seas.-naive', 'FT (MSE)', 'FT+rc1', 'FT (pinball)', 'Central.'], rotation=30, ha='right')
        if r == 0: ax.set_yscale('log')
        else: ax.axhline(0, color='#888888', lw=.6)
        ax.set_ylabel(yl); ax.set_title(f'{DS[k][0]}: ' + ('error size' if r == 0 else 'error offset')); letter(ax, 'abcd'[r * 2 + c])
fig.tight_layout(); save(fig, 'Fig04_perserver.png')

# ---------------- Fig. 5: offset share
bias = {'ECW-08': {f: np.mean(v['node_bias_share']) for f, v in J('cell9_discovery_forecasters_ecw08_v1.json')['forecasters'].items()}}
bias['ECW-08']['fedavg_ft_mse_rc1'] = np.mean([x['bias_share'] for x in J('cell11_discovery_biascorr_ecw08_v1.json')['forecast_stats']['fedavg_ft_mse_rc1']])
for k in DS: bias[DS[k][0]] = {f: np.mean([x['bias_share'] for x in v]) for f, v in fcj[k]['forecasters'].items()}
fs = ['reactive_last_hour', 'seasonal_naive_24h', 'fedavg_ft_mse', 'fedavg_ft_mse_rc1', 'fedavg_ft_pin90']
fig, ax = plt.subplots(figsize=(3.5, 2.9)); x = np.arange(3); w = .16
for i, f in enumerate(fs):
    ax.bar(x + (i - 2) * w, [bias[d][f] for d in ['ECW-08', 'ECW-09', 'Bitbrains']], w, color=COL[f], label=LAB[f])
ax.set_xticks(x); ax.set_xticklabels(['ECW-08\n(discovery)', 'ECW-09', 'Bitbrains']); ax.set_ylabel('Per-server offset share of MSE')
ax.set_ylim(0, .68); ax.legend(loc='lower center', bbox_to_anchor=(.45, 1.0), ncol=2, frameon=False); save(fig, 'Fig05_bias_share.png')

# ---------------- Fig. 6: MAE vs p95
fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.9))
for r, k in enumerate(DS):
    for c, reg in enumerate('PQ'):
        ax = axs[r, c]; scale = 1e3 if k == 'ecw' else 1e4
        for f in MK:
            m = 0.0 if f == 'oracle' else mae[k][f]
            ax.scatter(m * scale, np.mean(rgj[k][f'{reg}_{f}']['p95_per_seed']), marker=MK[f], color=COL[f], s=34 if f != 'oracle' else 70, label=LAB[f])
        if reg == 'P': ax.set_yscale('log')
        ax.set_xlabel(f'Forecast MAE (×10$^{{-{3 if k == "ecw" else 4}}}$)'); ax.set_ylabel('p95 latency (s)') if c == 0 else None
        ax.set_title(f'{DS[k][0]}, regime {reg}'); ax.margins(.08); letter(ax, 'abcd'[r * 2 + c])
fig.legend(*axs[0, 0].get_legend_handles_labels(), loc='lower center', ncol=6, frameon=False, bbox_to_anchor=(.5, -.01))
fig.tight_layout(rect=(0, .06, 1, 1)); save(fig, 'Fig06_mae_vs_p95.png')

# ---------------- Fig. 7: hourly p95, seed with median C1 difference
fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.6), sharex=True)
for r, k in enumerate(DS):
    s = int(np.argsort(rgj[k]['tests']['C1']['diffs'])[2])
    for c, reg in enumerate('PQ'):
        ax = axs[r, c]
        for f in ['oracle', 'reactive_last_hour', 'fedavg_ft_mse', 'fedavg_ft_mse_rc1'] + (['queue_only'] if reg == 'Q' else []):
            ax.plot(sim[k][s][reg][f]['per_hour_p95'], color=COL[f], lw=1, label=LAB[f],
                    ls='--' if f == 'fedavg_ft_mse_rc1' else (':' if f == 'queue_only' else '-'))
        if reg == 'P': ax.set_yscale('log')
        ax.set_xlim(0, 143); ax.set_xticks(range(0, 145, 24)); ax.set_title(f'{DS[k][0]} (seed {s}), regime {reg}')
        if c == 0: ax.set_ylabel('Hourly p95 latency (s)')
        letter(ax, 'abcd'[r * 2 + c])
for c in range(2): axs[1, c].set_xlabel('Test hour')
fig.legend(*axs[0, 1].get_legend_handles_labels(), loc='lower center', ncol=5, frameon=False, bbox_to_anchor=(.5, -.01))
fig.tight_layout(rect=(0, .05, 1, 1)); save(fig, 'Fig07_hourly.png')

# ---------------- Fig. 8: per-seed paired differences with Holm p
fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.15))
lab = {'C1': 'C1, regime P\nFedAvg+FT − reactive', 'C2': 'C2, regime Q\npinball − MSE', 'C3b': 'C3b, regime Q\nreactive − FedAvg+FT', 'C5': 'C5, regime P\nreactive − rc1'}
for j, h in enumerate(['C1', 'C2', 'C3b', 'C5']):
    ax = axs[j]
    for i, (k, cc) in enumerate([('ecw', '#0072B2'), ('bb', '#D55E00')]):
        d = np.array(rgj[k]['tests'][h]['diffs']); hw = tdist.ppf(.975, 4) * d.std(ddof=1) / np.sqrt(5)
        ax.scatter(np.full(5, i) + np.linspace(-.12, .12, 5), d, s=12, color=cc, alpha=.6)
        ax.errorbar(i + .3, d.mean(), yerr=hw, fmt='o', color=cc, ms=4, capsize=2)
        ax.text(i + .02, 1.01, (lambda q: 'p<0.001' if q < 0.001 else f'p={q:.3f}')(rgj[k]['tests'][h]['p_holm']), transform=ax.get_xaxis_transform(), ha='center', fontsize=7, color=cc)
    ax.axhline(0, color='#888888', lw=.6); ax.set_xticks([.15, 1.15]); ax.set_xticklabels(['ECW-09', 'Bitbrains'])
    ax.set_xlim(-.45, 1.6); ax.set_xlabel(lab[h], fontsize=7); letter(ax, 'abcd'[j])
axs[0].set_ylabel('Paired p95 difference (s)'); fig.tight_layout(); save(fig, 'Fig08_confirmatory_forest.png')

# ---------------- Fig. 9: per-hour Wilcoxon support
H = ['C1', 'C2', 'C3b', 'C5']; M = np.zeros((4, 10)); P = np.zeros((4, 10))
for j, k in enumerate(DS):
    for i, h in enumerate(H):
        for s, rr in enumerate(rgj[k]['tests'][h]['hourly']):
            M[i, j * 5 + s] = 100 * rr['hours_predicted_direction'] / rr['n']; P[i, j * 5 + s] = rr['p']
fig, ax = plt.subplots(figsize=(3.45, 2.35)); im = ax.imshow(M, cmap='Blues', vmin=40, vmax=100, aspect='auto')
for i in range(4):
    for c in range(10):
        ax.text(c, i, f'{M[i, c]:.0f}' + ('*' if P[i, c] < .05 else ''), ha='center', va='center', fontsize=7, color='white' if M[i, c] > 80 else 'black')
ax.set_yticks(range(4)); ax.set_yticklabels(['C1 (P)', 'C2 (Q)', 'C3b (Q)', 'C5 (P)']); ax.set_xticks(range(10)); ax.set_xticklabels(list(range(5)) * 2)
ax.axvline(4.5, color='white', lw=2); ax.set_xlabel('Seed (ECW-09 | Bitbrains)')
fig.colorbar(im, ax=ax, fraction=.05, pad=.02).set_label('Hours in predicted direction (%)'); save(fig, 'Fig09_hourly_support.png')

# ---------------- Fig. 10: load sweep
sw = J('cell18_secondary_load_sweep_v1.json'); rhos = np.array([.5, .6, .7, .8, .9])
fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.6), sharex=True)
for r, (k, tag) in enumerate([('ecw', 'ECW09'), ('bb', 'Bitbrains')]):
    get = lambda key: np.array([sw[f'{tag}_rho{int(x * 100)}'][key] for x in rhos])
    ax = axs[r, 0]
    for key, lb, cc, off in [('C1_dir', 'FedAvg+FT − reactive', '#0072B2', -.006), ('C5_dir', 'reactive − rc1', '#009E73', .006)]:
        a = get(key); ax.errorbar(rhos + off, a[:, 0], yerr=[a[:, 0] - a[:, 1], a[:, 2] - a[:, 0]], fmt='-o', ms=3, lw=1, capsize=2, color=cc, label=lb)
    ax.set_yscale('symlog', linthresh=10); ax.axhline(0, color='#888888', lw=.6); ax.set_ylabel('p95 difference (s)')
    ax.set_title(f'{DS[k][0]}, regime P'); letter(ax, 'ac'[r])
    ax = axs[r, 1]; a = get('C3b_dir')
    ax.errorbar(rhos, a[:, 0], yerr=[a[:, 0] - a[:, 1], a[:, 2] - a[:, 0]], fmt='-o', ms=3, lw=1, capsize=2, color='#D55E00', label='reactive − FedAvg+FT (regime Q)')
    ax.axhline(0, color='#888888', lw=.6); ax.set_title(f'{DS[k][0]}, regime Q'); letter(ax, 'bd'[r])
for c in range(2): axs[1, c].set_xlabel('Offered load ρ')
h1, l1 = axs[0, 0].get_legend_handles_labels(); h2, l2 = axs[0, 1].get_legend_handles_labels()
fig.legend(h1 + h2, l1 + l2, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(.5, -.005))
fig.tight_layout(rect=(0, .05, 1, 1)); save(fig, 'Fig10_load_sweep.png')
