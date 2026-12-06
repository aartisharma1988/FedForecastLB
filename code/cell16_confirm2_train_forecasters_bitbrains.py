# Source: Colab notebook used for every result in the manuscript; this file is that cell unchanged
# except that notebook shell commands (lines starting with "!") are commented out.
# Run in Google Colab, in the order of the file numbers. Results go to /content/drive/MyDrive/FedForecastLB.

# Cell 16 — FedForecastLB v3.4 CONFIRMATION 2 (Bitbrains fastStorage): train frozen forecasters, 5 seeds, save test forecasts (v1)
import os, json, copy, time, numpy as np, torch, torch.nn as nn
from google.colab import drive
drive.mount('/content/drive')

ROOT = '/content/drive/MyDrive/FedForecastLB'; RES = f'{ROOT}/results'
SRC = f'{ROOT}/data/bitbrains/bitbrains_cpu_hourly_720_v2.npy'
CK = f'{ROOT}/checkpoints/cell16_v1'; os.makedirs(CK, exist_ok=True)
FC = f'{ROOT}/forecasts/cell16_v1';  os.makedirs(FC, exist_ok=True)
OUT = f'{RES}/cell16_confirm_forecasters_bitbrains_v1.json'
assert os.path.exists(SRC), f'missing {SRC} (run Cell 15 v2 first)'
Y = np.load(SRC, allow_pickle=False).astype(np.float32); N_SRV, T = Y.shape
assert T == 720 and N_SRV >= 50, Y.shape
print('Bitbrains opened:', Y.shape, '| ckpt files:', len(os.listdir(CK)), '| forecast files:', len(os.listdir(FC)))

# ---- frozen configuration (plan v3.1, section 2) — identical to Cell 12
TR, VA, W, SEEDS, K = 504, 576, 24, [0, 1, 2, 3, 4], 50
HID = 32
FA_LR, FA_BS, FA_E, FA_RMAX, FA_PAT = 3e-3, 128, 5, 100, 10
FT_EP, FT_PAT = 30, 5
CE_LR, CE_BS, CE_EP, CE_PAT = 1e-3, 32, 30, 5
LOSSES = {'mse': None, 'pin90': 0.9}
torch.set_num_threads(max(1, os.cpu_count()))

class GRUF(nn.Module):
    def __init__(s):
        super().__init__(); s.gru = nn.GRU(1, HID, batch_first=True); s.head = nn.Linear(HID + 2, 1)
    def forward(s, x, tf):
        _, h = s.gru(x); return s.head(torch.cat([h[-1], tf], 1)).squeeze(1)

def windows(y, scale, t0, t1):
    idx = np.arange(max(t0, W), t1)
    xs = np.stack([y[t - W:t] for t in idx]) / scale
    hr = (idx % 24) / 24 * 2 * np.pi
    return (torch.tensor(xs).unsqueeze(-1), torch.tensor(np.stack([np.sin(hr), np.cos(hr)], 1), dtype=torch.float32),
            torch.tensor(y[idx] / scale))
def cat(ds): return tuple(torch.cat([d[k] for d in ds]) for k in range(3))

def loss_fn(p, y, q):
    if q is None: return ((p - y) ** 2).mean()
    e = y - p; return torch.maximum(q * e, (q - 1) * e).mean()

def train_epochs(m, data, epochs, gen, q, lr, bs):
    xs, tf, ys = data; opt = torch.optim.Adam(m.parameters(), lr=lr); m.train()
    for _ in range(epochs):
        perm = torch.randperm(len(ys), generator=gen)
        for b in range(0, len(ys), bs):
            j = perm[b:b + bs]; opt.zero_grad(); loss_fn(m(xs[j], tf[j]), ys[j], q).backward(); opt.step()

@torch.no_grad()
def evalloss(m, d, q): m.eval(); return float(loss_fn(m(d[0], d[1]), d[2], q))
@torch.no_grad()
def predict(m, d): m.eval(); return m(d[0], d[1]).numpy()

def fit_es(m, tr, va, max_ep, pat, gen, q, lr, bs):
    best, state, bad = evalloss(m, va, q), copy.deepcopy(m.state_dict()), 0
    for ep in range(1, max_ep + 1):
        train_epochs(m, tr, 1, gen, q, lr, bs); v = evalloss(m, va, q)
        if v < best - 1e-7: best, state, bad = v, copy.deepcopy(m.state_dict()), 0
        else:
            bad += 1
            if bad >= pat: break
    m.load_state_dict(state)

def avg_states(states, w):
    w = np.asarray(w, float) / np.sum(w)
    return {k: sum(wi * st[k].float() for wi, st in zip(w, states)) for k in states[0]}

def fedavg(s, srv, D, q, tag):
    ck = f'{CK}/{tag}_ckpt.pt'; torch.manual_seed(s); g, local = GRUF(), GRUF()
    if os.path.exists(ck):
        c = torch.load(ck); g.load_state_dict(c['state']); r0, best, bstate, br = c['r'], c['best'], c['best_state'], c['best_r']
        print(f'   [resume] {tag} from round {r0}')
    else:
        r0, best, bstate, br = 0, float('inf'), None, 0
    t0 = time.time(); r = r0
    if r0 - br >= FA_PAT or r0 >= FA_RMAX: return bstate, {'best_round': br, 'stopped_round': r0, 'hit_max': r0 >= FA_RMAX and r0 - br < FA_PAT}
    for r in range(r0 + 1, FA_RMAX + 1):
        gen = torch.Generator().manual_seed(s * 100000 + r); states, wts = [], []
        for i in srv:
            local.load_state_dict(g.state_dict()); train_epochs(local, D[i][0], FA_E, gen, q, FA_LR, FA_BS)
            states.append(copy.deepcopy(local.state_dict())); wts.append(len(D[i][0][2]))
        g.load_state_dict(avg_states(states, wts))
        v = float(np.mean([evalloss(g, D[i][1], q) for i in srv]))
        if v < best - 1e-7: best, bstate, br = v, copy.deepcopy(g.state_dict()), r
        torch.save({'r': r, 'state': g.state_dict(), 'best': best, 'best_state': bstate, 'best_r': br}, ck)
        if r % 10 == 0: print(f'   {tag} round {r:3d}  val {v:.5f}  best r{br} {best:.5f}  ({time.time()-t0:.0f}s)')
        if r - br >= FA_PAT: break
    return bstate, {'best_round': br, 'stopped_round': r, 'hit_max': r == FA_RMAX and r - br < FA_PAT}

idx_te = np.arange(VA, T); stops = {}
for s in SEEDS:
    final = f'{FC}/s{s}_forecasts.npz'
    if os.path.exists(final):
        print(f'[resume] seed {s} complete'); stops.update(json.load(open(f'{CK}/s{s}_stops.json'))); continue
    srv = np.sort(np.random.default_rng(s).choice(N_SRV, K, replace=False))
    scale = {i: float(Y[i, :TR].mean()) + 1e-6 for i in srv}
    D = {i: (windows(Y[i], scale[i], 0, TR), windows(Y[i], scale[i], TR, VA), windows(Y[i], scale[i], VA, T)) for i in srv}
    st_s = {}
    for ln, q in LOSSES.items():
        part = f'{FC}/s{s}_ft_{ln}.npy'
        if os.path.exists(part): print(f'[resume] seed {s} {ln} fine-tune saved'); st_s[f's{s}_{ln}'] = json.load(open(f'{CK}/s{s}_{ln}_stop.json')); continue
        bstate, info = fedavg(s, srv, D, q, f's{s}_{ln}')
        json.dump(info, open(f'{CK}/s{s}_{ln}_stop.json', 'w')); st_s[f's{s}_{ln}'] = info
        gen = torch.Generator().manual_seed(s); P = []
        for i in srv:
            m = GRUF(); m.load_state_dict(bstate); fit_es(m, D[i][0], D[i][1], FT_EP, FT_PAT, gen, q, FA_LR, FA_BS)
            P.append(predict(m, D[i][2]) * scale[i])
        np.save(part, np.stack(P)); print(f'   seed {s} {ln}: FedAvg best r{info["best_round"]} -> fine-tuned forecasts saved')
    part_c = f'{FC}/s{s}_central.npy'
    if not os.path.exists(part_c):
        torch.manual_seed(s); m = GRUF(); gen = torch.Generator().manual_seed(s)
        fit_es(m, cat([D[i][0] for i in srv]), cat([D[i][1] for i in srv]), CE_EP, CE_PAT, gen, None, CE_LR, CE_BS)
        np.save(part_c, np.stack([predict(m, D[i][2]) * scale[i] for i in srv])); print(f'   seed {s} central: saved')
    np.savez(final, servers=srv, hours=idx_te, y_true=Y[srv][:, VA:T], last_value=Y[srv][:, idx_te - 1],
             seasonal_naive_24h=Y[srv][:, idx_te - 24], fedavg_ft_mse=np.load(f'{FC}/s{s}_ft_mse.npy'),
             fedavg_ft_pin90=np.load(f'{FC}/s{s}_ft_pin90.npy'), central=np.load(part_c), y_train_max=Y[srv, :TR].max(1))
    json.dump(st_s, open(f'{CK}/s{s}_stops.json', 'w')); stops.update(st_s); print(f'seed {s}: all forecasts saved -> {final}')

# ---- forecast-side summary and C4
def rc1(P, Yt):
    r = np.zeros_like(P); r[:, 1:] = (Yt - P)[:, :-1]; return P + r
rows = {}
for s in SEEDS:
    F = np.load(f'{FC}/s{s}_forecasts.npz'); Yt = F['y_true']
    preds = {'seasonal_naive_24h': F['seasonal_naive_24h'], 'reactive_last_hour': F['last_value'],
             'fedavg_ft_mse': F['fedavg_ft_mse'], 'fedavg_ft_mse_rc1': rc1(F['fedavg_ft_mse'], Yt),
             'fedavg_ft_pin90': F['fedavg_ft_pin90'], 'central': F['central']}
    for k, P in preds.items():
        e = P - Yt; nb = e.mean(1)
        rows.setdefault(k, []).append({'median_mae': float(np.median(np.abs(e).mean(1))), 'signed': float(e.mean()),
                                       'bias_share': float((nb ** 2).mean() / max((e ** 2).mean(), 1e-30))})
print(f'\n{"forecaster (Bitbrains)":24s} {"median MAE":>12s} {"signed err":>12s} {"bias share":>11s}   (mean of 5 seeds)')
for k, v in rows.items():
    print(f'{k:24s} {np.mean([x["median_mae"] for x in v]):12.7f} {np.mean([x["signed"] for x in v]):12.7f} {np.mean([x["bias_share"] for x in v]):11.3f}')
ratio = [a['median_mae'] / b['median_mae'] for a, b in zip(rows['fedavg_ft_mse'], rows['central'])]
c4 = {'ratio_per_seed': ratio, 'mean_ratio': float(np.mean(ratio)), 'pass': bool(np.mean(ratio) <= 1.2)}
print(f'\nC4 (FedAvg+FT MAE within 20% of centralized): mean ratio {c4["mean_ratio"]:.3f} ->', 'PASS' if c4['pass'] else 'FAIL')
print('FedAvg stopping:', {k: (v['best_round'], v['stopped_round'], 'HIT MAX' if v['hit_max'] else 'plateau') for k, v in stops.items()})
json.dump({'forecasters': rows, 'C4': c4, 'stops': stops}, open(OUT, 'w'), indent=2); print('Saved ->', OUT)
