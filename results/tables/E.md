### Experiment E (validation, nats per image)

| Setting | Seeds | Reconstruction | KL | Negative ELBO |
|---|---|---|---|---|
| beta=0 | 1 | 216.42 | 227.33 | 443.75 |
| beta=1 | 1 | 224.72 | 15.90 | 240.62 |

Mean ± standard deviation over seeds 1345 and 1346 where two seeds were run.
Negative ELBO uses beta = 1 for every run.

| Run | β | d | Seed | Reconstruction | KL | Negative ELBO |
|---|---|---|---|---|---|---|
| beta0 | 0.0 | 12 | 1345 | 216.42 | 227.33 | 443.75 |
| baseline | 1.0 | 12 | 1345 | 224.72 | 15.90 | 240.62 |
