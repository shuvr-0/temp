### Final test-set results (10,000 images, nats per image)

| Run | β | d | Seed | Reconstruction | KL | Negative ELBO |
|---|---|---|---|---|---|---|
| baseline | 1.0 | 12 | 1345 | 226.70 | 15.89 | 242.59 |
| baseline_s1346 | 1.0 | 12 | 1346 | 226.50 | 16.08 | 242.58 |
| beta0.25 | 0.25 | 12 | 1345 | 220.60 | 27.53 | 248.13 |
| beta0.25_s1346 | 0.25 | 12 | 1346 | 220.22 | 28.16 | 248.39 |
| beta2 | 2.0 | 12 | 1345 | 234.55 | 10.32 | 244.87 |
| beta2_s1346 | 2.0 | 12 | 1346 | 233.89 | 10.48 | 244.37 |
| latent3 | 1.0 | 3 | 1345 | 244.29 | 8.04 | 252.33 |
| latent3_s1346 | 1.0 | 3 | 1346 | 243.78 | 8.01 | 251.80 |
| beta0 | 0.0 | 12 | 1345 | 218.37 | 227.40 | 445.77 |
| collapse_beta10 | 10.0 | 12 | 1345 | 262.91 | 3.74 | 266.65 |

Negative ELBO uses beta = 1 for every run. Settings were fixed on validation data before this was run.
