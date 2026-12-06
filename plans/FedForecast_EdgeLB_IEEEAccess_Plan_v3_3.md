# Research plan v3.3: amendment to plan v3.2 (CPU variate identification and hourly aggregation rule)

Locked on 6 Dec 2026, after the Cell 14 structure audit and before any Bitbrains preprocessing, training or simulation. Everything in plans v3.1 and v3.2 stays in force; this amendment fills in v3.2 rules 1 and 4.

## 1. Facts from the Cell 14 structure audit

The GIFT-Eval copy of Bitbrains fastStorage has 1,250 series. The 5-minute version has 8,640 points per series (exactly 30 days), with 2 target variates and 5 covariates. The dataset metadata does not name the variates, so v3.2 rule 1 required a decision before training.

## 2. CPU variate identification (implements v3.2 rule 1)

The original GWA-T-12 columns are: timestamp; CPU cores; CPU capacity provisioned (MHz); CPU usage (MHz); CPU usage (%); memory provisioned (KB); memory usage (KB); disk read and write throughput (KB/s); network receive and transmit throughput (KB/s). CPU usage in MHz equals CPU usage in percent times the fixed provisioned capacity divided by 100, so the CPU target moves in a fixed ratio with another CPU column.

Primary test: for each target variate j and covariate k, compute the per-VM ratio target_j / covariate_k over 5-minute points where both values exist and the covariate is above zero, and take the coefficient of variation (CV) of that ratio. The CPU target is the target variate for which some covariate gives a median CV across VMs below 0.05, provided exactly one target variate meets this.

Fallback (only if the primary test does not single out one variate): the CPU target is the variate whose median value is below 10^4 while the other's median is above 10^4 (memory in KB).

If neither test singles out one variate, preprocessing stops and the confirmation set is reconsidered before any training.

## 3. Hourly aggregation and missing values (implements v3.2 rules 2 and 4)

Each series is cut into 720 consecutive blocks of 12 five-minute points, starting at the series' own first point. An hourly value is the mean of the non-missing 5-minute values in its block. It is missing only if all 12 points are missing. A VM is included only if none of its 720 hourly values is missing, its training-period (hours 0–503) maximum is above zero, and its training-period standard deviation is above zero.

The model's hour-of-day feature stays index-based (index mod 24), as frozen in v3.1. If the series start times differ, Cell 15 reports it, and the manuscript states the phase offset.

## 4. Unchanged

Global min-max scaling over included VMs; at least 50 included VMs; the 5-seed sampling rule; and the full frozen v3.1 model, simulator and statistics.
