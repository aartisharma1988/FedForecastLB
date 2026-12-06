# FedForecastLB

Code, pre-registered study plans and results for the manuscript

**"Federated Workload Forecasting for Edge Load Balancing: A Trace-Driven Evaluation of Dispatch Regimes, Quantile Training and Bias Correction"**
Arti Sharma, Rajendra Prasad Mahapatra, Vineet Sharma and Nripendra Narayan Das (submitted to *IEEE Access*).

The study asks whether a federated, personally fine-tuned workload forecaster that is accurate on real edge traces also lowers task latency, and whether the answer depends on how the dispatcher uses the forecast. Hypotheses were fixed on one month of edge-server traces (ECW-08) and tested once on the next month (ECW-09) and on Bitbrains enterprise virtual machines.

## What is in this repository

| Folder | Contents |
|---|---|
| `notebook/` | `FedForecastLB_colab.ipynb`: the Google Colab notebook that produced every result, outputs removed |
| `code/` | The same 21 notebook cells as separate Python files, numbered in run order |
| `plans/` | Dated study plans v2 to v3.4, written before each confirmation dataset was opened |
| `results/summaries/` | JSON summary saved by each cell (forecast accuracy, latency, all confirmatory tests) |
| `results/ecw09/`, `results/bitbrains/` | Per-seed test-week forecasts (`forecasts_s*.npz`) and simulator outputs (`sim_s*.json`) |
| `scripts/verify_tests.py` | Recomputes the confirmatory tests and latency tables from the per-seed files |
| `scripts/make_figures.py` | Regenerates the result figures (Figs. 3–10) from `results/` |
| `figures/` | The ten manuscript figures (PNG) |

## Quick check without a GPU (about one minute)

```bash
pip install -r requirements.txt
python scripts/verify_tests.py      # prints C1–C5 results and checks them against the saved summaries
python scripts/make_figures.py      # writes figures/regenerated/Fig03–Fig10
```

## Full reproduction in Google Colab

1. Open `notebook/FedForecastLB_colab.ipynb` in Google Colab (File → Upload notebook).
2. Run the cells in order. Each cell mounts Google Drive and writes to `/content/drive/MyDrive/FedForecastLB/`.
3. Every cell saves checkpoints and skips finished work, so after a disconnect re-run the same cell.

| Cell | Role | Data |
|---|---|---|
| 0–1 | Download and audit ECW traces; baseline errors | ECW-08 |
| 2–8 | Pilot runs and diagnosis (reported as protocol history) | ECW-08 |
| 9–11 | Discovery: frozen forecaster configuration, both regimes, rc1 correction | ECW-08 |
| 12–13 | Confirmation 1: train forecasters, regimes P and Q, tests C1–C5 | ECW-09 |
| 14–15 | Download Bitbrains (GIFT-Eval copy), identify CPU variate, preprocess | Bitbrains |
| 16–17 | Confirmation 2: train forecasters, regimes P and Q, tests C1–C5 | Bitbrains |
| 18 | Exploratory load sweep, ρ = 0.5–0.8 | both |

`cell15_v1` stopped by design when its locked variate test failed; `cell15_v2` implements plan v3.4. Both are kept as run.

## Data sources

The raw traces are not redistributed here; the cells download them.

- **ECW** (edge cloud workload, hourly upload bandwidth, Aug. and Sep. 2022): released with DynEformer, https://github.com/hsy23/ECWDataset (S. Huang et al., KDD 2023).
- **Bitbrains GWA-T-12 fastStorage**: the GIFT-Eval copy on Hugging Face, dataset `Salesforce/GiftEval`, folder `bitbrains_fast_storage` (original trace: S. Shen, V. van Beek and A. Iosup, CCGrid 2015).

Please follow the terms of each source.

## Main settings (frozen in plan v3.1)

50 servers per seed, 5 seeds; split 504 / 72 / 144 hours (train / validation / test); one-layer GRU, hidden size 32, 24-hour input window, hour-of-day sine and cosine added before the output layer; FedAvg with 5 local epochs, batch 128, Adam lr 3×10⁻³, at most 100 rounds, patience 10; local fine-tuning; MSE or pinball (q = 0.9) loss; offered load ρ = 0.9; capacities {1, 2, 4}; one-sided paired t-tests across seeds with Holm correction.

## Main results (ρ = 0.9, mean of 5 seeds)

| Test | ECW-09 | Bitbrains |
|---|---|---|
| C1: under hourly placement, federated forecaster p95 above reactive | +2,675.9 s, pass | +9,976.1 s, pass |
| C2: under queue-aware dispatch, pinball p95 above MSE | +9.0 s, pass | +8.3 s, pass |
| C3a: oracle gain over reactive below 5% | 3.32%, pass | 4.20%, pass |
| C3b: under queue-aware dispatch, federated forecaster p95 below reactive | 3.1 s, pass | 2.2 s, pass |
| C4: federated MAE within 20% of centralized | ratio 1.090, pass | ratio 0.994, pass |
| C5: rc1 correction p95 below reactive | 992.5 s, pass | 3,266.1 s, fail (p = 0.19) |

## Citation

If you use this code, please cite the manuscript (details will be added on publication).

## License

Code: MIT License (see `LICENSE`). Results files in `results/` are released under the same terms.
