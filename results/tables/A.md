### Experiment A (validation, nats per image)

| Setting | Seeds | Reconstruction | KL | Negative ELBO |
|---|---|---|---|---|
| beta=0.25 | 2 | 218.38 ± 0.25 | 27.86 ± 0.46 | 246.24 ± 0.21 |
| beta=1 | 2 | 224.63 ± 0.12 | 15.99 ± 0.13 | 240.63 ± 0.01 |
| beta=2 | 2 | 232.34 ± 0.42 | 10.41 ± 0.10 | 242.75 ± 0.32 |

Mean ± standard deviation over seeds 1345 and 1346 where two seeds were run.
Negative ELBO uses beta = 1 for every run.

| Run | β | d | Seed | Reconstruction | KL | Negative ELBO |
|---|---|---|---|---|---|---|
| beta0.25 | 0.25 | 12 | 1345 | 218.56 | 27.53 | 246.09 |
| beta0.25_s1346 | 0.25 | 12 | 1346 | 218.21 | 28.18 | 246.39 |
| baseline | 1.0 | 12 | 1345 | 224.72 | 15.90 | 240.62 |
| baseline_s1346 | 1.0 | 12 | 1346 | 224.55 | 16.08 | 240.63 |
| beta2 | 2.0 | 12 | 1345 | 232.63 | 10.34 | 242.97 |
| beta2_s1346 | 2.0 | 12 | 1346 | 232.04 | 10.48 | 242.52 |
