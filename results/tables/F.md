### Experiment F (validation, nats per image)

| Setting | Seeds | Reconstruction | KL | Negative ELBO |
|---|---|---|---|---|
| seed=1345 | 1 | 224.72 | 15.90 | 240.62 |
| seed=1346 | 1 | 224.55 | 16.08 | 240.63 |

Mean ± standard deviation over seeds 1345 and 1346 where two seeds were run.
Negative ELBO uses beta = 1 for every run.

| Run | β | d | Seed | Reconstruction | KL | Negative ELBO |
|---|---|---|---|---|---|---|
| baseline | 1.0 | 12 | 1345 | 224.72 | 15.90 | 240.62 |
| baseline_s1346 | 1.0 | 12 | 1346 | 224.55 | 16.08 | 240.63 |
