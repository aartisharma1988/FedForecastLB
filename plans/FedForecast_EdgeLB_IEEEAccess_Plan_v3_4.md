# Research plan v3.4: amendment to plan v3.3 (CPU variate resolved)

Locked on 6 Dec 2026, after Cell 15 (v1) stopped at the identification step and before any Bitbrains preprocessing output, training or simulation.

## 1. What happened

Both locked identification tests in v3.3 failed. The primary test compared each target variate only with the five covariates, and no pair gave a near-constant ratio (median CV 0.80 to 1.71). The fallback failed because both target medians are below 10^4 (58.5 and 1.0). The test design did not foresee that both target variates could be CPU columns.

## 2. Evidence from the Cell 15 (v1) printout

- Target 0: median 58.5, 99th percentile 21,578, maximum 63,877. This is consistent with CPU usage in MHz (the maximum is about 22 cores at 2.9 GHz).
- Target 1: median 1.0, 99th percentile 103.9, 97% of values between 0 and 100. This is consistent with CPU usage in percent.
- Covariate 0: median 92,273, maximum 4.0 × 10^8. This is consistent with memory usage in KB.
- Covariates 1–4: medians 0 to 1.7, with heavy tails. This is consistent with disk read/write and network receive/transmit throughput in KB/s.

## 3. Decision

Confirming check (fixed before running): the per-VM ratio target 0 / target 1 must have a median CV below 0.05, as expected when CPU MHz equals CPU percent times a fixed provisioned capacity divided by 100. If it does, target 0 (CPU usage, MHz) is the CPU target. If it does not, preprocessing stops again.

Unit choice does not affect results. The forecaster scales each server by its own training mean, and the simulator maps load through each server's own training maximum. CPU in MHz and CPU in percent differ by a constant factor per VM, so they give identical normalized inputs. This statement is reported in the manuscript.

## 4. Unchanged

All other v3.1–v3.3 rules: hourly aggregation and missing-value rule, inclusion rule, global min-max scaling, at least 50 VMs, sampling, model, simulator and statistics.
