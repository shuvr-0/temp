### Experiment B (validation, nats per image)

| Setting | Seeds | Reconstruction | KL | Negative ELBO |
|---|---|---|---|---|
| d=3 | 2 | 242.06 ± 0.37 | 8.03 ± 0.01 | 250.09 ± 0.38 |
| d=12 | 2 | 224.63 ± 0.12 | 15.99 ± 0.13 | 240.63 ± 0.01 |

Mean ± standard deviation over seeds 1345 and 1346 where two seeds were run.
Negative ELBO uses beta = 1 for every run.

| Run | β | d | Seed | Reconstruction | KL | Negative ELBO |
|---|---|---|---|---|---|---|
| latent3 | 1.0 | 3 | 1345 | 242.32 | 8.04 | 250.36 |
| latent3_s1346 | 1.0 | 3 | 1346 | 241.80 | 8.02 | 249.82 |
| baseline | 1.0 | 12 | 1345 | 224.72 | 15.90 | 240.62 |
| baseline_s1346 | 1.0 | 12 | 1346 | 224.55 | 16.08 | 240.63 |
