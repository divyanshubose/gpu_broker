# Trace replay results

Trace: `01a_trace.csv` — 493 usable rows, 480 jobs after idempotent dedupe, simulated 161.2 h in 23.4 s of real time (seed 1234).

## Data cleaning

- rows read: 494
- timestamp offset converted to utc: 15
- gpus 3 rounded up to 4: 1
- rejected gpus 16 exceeds largest node: 1
- exact duplicate rows dropped by idempotency key: 13

## Summary

| run | total cost | idle cost | utilisation | started ≤10 min | high-pri p95 | launches | capacity fails | never-ready | drains |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fair | $3,236.28 | $985.17 | 70% | 72% | 7.7 min | 170 | 15 | 4 | 3 |
| fifo | $3,245.08 | $994.31 | 69% | 72% | 7.7 min | 170 | 15 | 4 | 0 |
| fair, smallest-node sizing | $2,748.05 | $477.20 | 83% | 56% | 19.4 min | 240 | 51 | 7 | 17 |
| fair, reaper 10 min | $3,385.60 | $1,134.26 | 66% | 72% | 7.8 min | 160 | 14 | 5 | 3 |
| fair, reaper 30 min | $3,512.84 | $1,256.49 | 64% | 71% | 8.0 min | 126 | 12 | 4 | 3 |
| fair, spot for low priority | $3,013.84 | $948.37 | 69% | 72% | 7.6 min | 183 | 1 | 8 | 3 |

## Wait time per team (minutes from submit to start)

| team | jobs | fair p50 / p95 / p99 / max | fifo p50 / p95 / p99 / max |
|---|---:|---:|---:|
| forecast | 64 | 0.0 / 7.3 / 7.9 / 8.0 | 0.0 / 7.6 / 7.9 / 8.0 |
| nlp | 81 | 4.8 / 7.7 / 10.8 / 21.9 | 4.7 / 7.7 / 10.8 / 21.9 |
| platform | 24 | 0.0 / 9.0 / 10.0 / 10.3 | 0.0 / 48.7 / 53.4 / 53.6 |
| speech | 56 | 6.2 / 20.6 / 27.8 / 32.4 | 6.2 / 20.6 / 25.7 / 27.7 |
| vision | 255 | 7.8 / 67.2 / 71.2 / 75.2 | 7.8 / 64.4 / 66.9 / 67.7 |
| **ALL** | 480 | 5.8 / 64.5 / 69.9 / 75.2 | 5.8 / 62.7 / 66.6 / 67.7 |

## Cost per team, fair policy (whole run)

| team | GPU-hours | busy | startup | idle | minimum | failed launch | total |
|---|---:|---:|---:|---:|---:|---:|---:|
| speech | 985.6 | $1049.94 | $41.96 | $38.08 | $0.01 | $3.25 | **$1133.25** |
| vision | 381.4 | $410.52 | $21.09 | $307.76 | $0.69 | $2.12 | **$742.18** |
| nlp | 369.3 | $393.48 | $27.04 | $228.16 | $0.25 | $0.25 | **$649.18** |
| forecast | 167.6 | $180.65 | $10.17 | $167.09 | $0.10 | $0.00 | **$358.00** |
| platform | 192.8 | $216.53 | $2.54 | $134.56 | $0.04 | $0.00 | **$353.68** |

## Robustness across 5 provider seeds — mean (min–max)

| metric | fair | fifo |
|---|---:|---:|
| total cost $ | 3251.0 (3206.2–3293.4) | 3259.7 (3213.1–3301.7) |
| forecast p95 wait (min) | 7.3 (6.9–7.7) | 7.3 (6.9–7.7) |
| nlp p95 wait (min) | 7.7 (7.5–7.9) | 7.7 (7.4–7.9) |
| platform p95 wait (min) | 19.8 (9.6–47.2) | 50.9 (47.2–53.5) |
| speech p95 wait (min) | 19.1 (16.7–22.6) | 18.9 (16.7–22.6) |
| vision p95 wait (min) | 68.1 (66.5–69.8) | 66.2 (64.2–68.1) |
