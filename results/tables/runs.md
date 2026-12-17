### Run table

| Run | β | d | Seed | Epochs | LR | Batch | Hardware | Train time (s) | Val negative ELBO (last epoch) | Outcome | Purpose |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 1.0 | 12 | 1345 | 20 | 0.001 | 128 | Intel(R) Arc(TM) B580 Graphics | 46.1 | 240.63 | completed | Baseline; also beta=1 for A, d=12 for B, seed 1345 for F |
| baseline_quick | 1.0 | 12 | 1345 | 2 | 0.001 | 128 | Intel(R) Arc(TM) B580 Graphics | 2.3 | 297.26 | completed | --quick smoke test (5,000 images, 2 epochs); not used in the report |
| baseline_s1346 | 1.0 | 12 | 1346 | 20 | 0.001 | 128 | Intel(R) Arc(TM) B580 Graphics | 45.2 | 240.69 | completed | Second seed for A and B; seed 1346 for F |
| beta0 | 0.0 | 12 | 1345 | 20 | 0.001 | 128 | Intel(R) Arc(TM) B580 Graphics | 46.6 | 443.75 | completed | E |
| beta0.25 | 0.25 | 12 | 1345 | 20 | 0.001 | 128 | Intel(R) Arc(TM) B580 Graphics | 43.7 | 246.12 | completed | A |
| beta0.25_s1346 | 0.25 | 12 | 1346 | 20 | 0.001 | 128 | Intel(R) Arc(TM) B580 Graphics | 43.7 | 246.37 | completed | A, second seed |
| beta2 | 2.0 | 12 | 1345 | 20 | 0.001 | 128 | Intel(R) Arc(TM) B580 Graphics | 43.3 | 242.94 | completed | A |
| beta2_s1346 | 2.0 | 12 | 1346 | 20 | 0.001 | 128 | Intel(R) Arc(TM) B580 Graphics | 43.6 | 242.56 | completed | A, second seed |
| collapse_beta10 | 10.0 | 12 | 1345 | 20 | 0.001 | 128 | Intel(R) Arc(TM) B580 Graphics | 44.4 | 264.86 | completed | D: collapse caused on purpose |
| latent3 | 1.0 | 3 | 1345 | 20 | 0.001 | 128 | Intel(R) Arc(TM) B580 Graphics | 45.2 | 250.37 | completed | B |
| latent3_s1346 | 1.0 | 3 | 1346 | 20 | 0.001 | 128 | Intel(R) Arc(TM) B580 Graphics | 45.8 | 249.89 | completed | B, second seed |

Val negative ELBO here is the last-epoch log value (one sample of z per image);
the experiment tables re-evaluate each checkpoint with a fixed sampling seed.
