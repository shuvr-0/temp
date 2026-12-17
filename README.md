# Variational-Autoencoder

**Demo video:** _link goes here once uploaded_

A Variational Autoencoder (VAE) learns a probabilistic latent representation of data. The encoder maps an input to a distribution over a latent space, and the decoder reconstructs the input from a sample of that distribution. Training maximises the Evidence Lower Bound (ELBO). This project trains a VAE on Fashion-MNIST (CSE 755).

## Team

| GitHub username | Real name | Student ID | Areas owned |
|---|---|---|---|
| shuvr-0 | _TODO_ | _TODO_ | All eight areas (solo project) |

## Setup

Tested on Windows 11 with Python 3.12 and an Intel Arc B580 GPU (PyTorch XPU backend). The code picks the best device on its own: NVIDIA CUDA, then Intel Arc (XPU), then CPU. Pass `--device cpu` to force the CPU.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# Intel Arc GPU (XPU build of PyTorch):
pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/xpu
# NVIDIA GPU instead: use --index-url https://download.pytorch.org/whl/cu126
# CPU only: leave out --index-url
pip install -r requirements.txt
```

Fashion-MNIST (about 30 MB) is downloaded into `data/` on the first run. `data/` and `checkpoints/` are ignored by git.

## Reproducing the results

Run everything from the repository root with the virtual environment active. Times are measured on an Intel Arc B580 (Windows 11, PyTorch 2.9.1+xpu).

| Command | What it does | Expected output | Time |
|---|---|---|---|
| `python -m pytest -q` | The three required tests, plus a gradient check | `4 passed` | ~3 s |
| `python experiments/run_all.py --quick` | Tests, then a 2-epoch baseline on 5,000 images | Validation loss 323.99 after epoch 1, 297.26 after epoch 2 | ~8 s |
| `python experiments/run_all.py --retrain` | Trains all 10 runs from scratch, then every figure and table | Everything under `results/` (see below) | ~8 min |
| `python experiments/run_all.py` | Same, but reuses checkpoints already in `checkpoints/` | Same files, byte-identical | ~15 s with checkpoints |

Single steps:

```powershell
python -m src.train configs/baseline.yaml --quick     # 5,000 images, 2 epochs
python -m src.train configs/baseline.yaml             # one full run (~45 s, 20 epochs)
python -m src.figures configs/baseline.yaml           # reconstruction and sample grids, loss curves
python -m src.compare A                               # experiment table (A, B, E or F)
python -m src.explore traverse configs/baseline.yaml  # also: interpolate, collapse <normal> <collapsed>
python -m src.latent_plots configs/latent3.yaml       # class-coloured scatter of posterior means
python -m src.final_test                              # final test-set numbers
python -m src.run_table                               # table of every run
```

### What each output is

| File | Contents |
|---|---|
| `results/<run>/log.csv` | Per epoch, train and validation: total loss, reconstruction, KL and the KL of each latent dimension (nats per image) |
| `results/<run>/summary.json` | Settings, epochs run, device, hardware and training time |
| `results/<run>/reconstructions.png`, `samples.png`, `loss_curves.png` | Validation inputs and reconstructions; 64 samples from the prior; loss curves |
| `results/latent3*/latent_scatter.png` | Experiment B: posterior means coloured by class, z1–z2, z1–z3, z2–z3 |
| `results/baseline/traversal.png`, `interpolation.png` | Experiment C |
| `results/collapse/kl_per_dim.png`, `.md` | Experiment D: KL per latent dimension, baseline against β = 10 |
| `results/tables/A.md`, `B.md`, `E.md`, `F.md` | Validation reconstruction, KL and negative ELBO, mean ± standard deviation over seeds |
| `results/tables/test.md` | Final test-set numbers for every run |
| `results/tables/runs.md` | Every run with settings, hardware, training time and outcome |

All experiment choices use the validation split. The test split is only read by `src.final_test` (and by `python -m src.evaluate <config> --split test --final`), after every setting was fixed.

Expected key numbers (validation, nats per image): baseline negative ELBO 240.63 ± 0.01 over two seeds; β = 0.25 / 1 / 2 give reconstruction 218.38 / 224.63 / 232.34 and KL 27.86 / 15.99 / 10.41; latent size 3 gives 250.09.

---

## Appendix A: Settings and Working

### A.1 Settings

Every run uses these settings unless the experiment table below changes one of them.

| Setting | Value |
|---|---|
| Dataset | Fashion-MNIST via `torchvision` (28×28 grayscale, 10 classes) |
| Split | 60,000 train images → 55,000 train / 5,000 validation (split with seed 1345); 10,000 test images used only for final numbers |
| Input preprocessing | Pixels scaled to [0, 1], flattened to 784 |
| Encoder | 784 → 400 (ReLU) → two heads: μ (*d*), log σ² (*d*) |
| Latent dimension *d* | 12 (baseline); 3 (experiment B) |
| Decoder | *d* → 400 (ReLU) → 784 (Sigmoid) |
| Prior p(z) | 𝒩(0, I) |
| Likelihood / reconstruction loss | Bernoulli: binary cross-entropy, summed over pixels |
| Regulariser | Closed-form KL, weighted by β: 1 (baseline); 0.25 and 2 (experiment A); 0 (experiment E) |
| Optimiser | Adam, learning rate 1 × 10⁻³ (β₁ = 0.9, β₂ = 0.999) |
| Batch size | 128 |
| Epochs | 20 |
| Weight initialisation | Framework default (Kaiming uniform for linear layers) |
| Random seed | 1345 (all runs); 1346 as the second seed for experiment F and for repeating the compared runs in A and B |

### A.1b Experiments

| ID | What changes | Runs |
|---|---|---|
| Baseline | — | *d* = 12, β = 1, seed 1345 |
| A | β | β = 0.25, 1, 2 (*d* = 12) |
| B | Latent size | *d* = 3 vs *d* = 12 (β = 1) |
| C | — (uses the baseline model) | Latent traversals from −3 to 3; interpolation between two classes |
| D | Posterior collapse, caused on purpose with a large β | β = 10 (*d* = 12, seed 1345) vs baseline, KL per latent dimension |
| E | β | β = 0 (plain autoencoder behaviour) |
| F | Seed | Baseline with seeds 1345 and 1346 |

### A.2 Working

#### Step 1: The objective (ELBO)

We want to maximise the log-likelihood log p(x), which cannot be computed directly. Introducing the encoder q(z|x) and applying Jensen's inequality gives a lower bound:

```
log p(x) = log ∫ p(x|z) p(z) dz
         = log E_q(z|x) [ p(x|z) p(z) / q(z|x) ]
         ≥ E_q(z|x) [ log p(x|z) ] − KL( q(z|x) ‖ p(z) )      ← ELBO
```

The training loss is the negative ELBO:

```
L(x) = −E_q(z|x)[ log p(x|z) ]  +  KL( q(z|x) ‖ p(z) )
        └── reconstruction ──┘     └── regularisation ──┘
```

#### Step 2: Reparameterisation trick

Sampling z ~ 𝒩(μ, σ²) directly cannot be backpropagated through. Instead we sample noise and shift it:

```
ε ~ 𝒩(0, I)
σ = exp(0.5 · log σ²)
z = μ + σ ⊙ ε
```

Gradients now flow through μ and σ, and the randomness lives only in ε.

#### Step 3: Closed-form KL term

For q = 𝒩(μ, diag σ²) and p = 𝒩(0, I), summed over the *d* latent dimensions:

```
KL = −½ · Σⱼ ( 1 + log σⱼ² − μⱼ² − σⱼ² )
```

#### Step 4: Reconstruction term

The decoder outputs pixel probabilities x̂ ∈ (0, 1). Treating each pixel as Bernoulli:

```
−log p(x|z) = −Σᵢ [ xᵢ log x̂ᵢ + (1 − xᵢ) log(1 − x̂ᵢ) ]     (binary cross-entropy)
```

#### Step 5: Worked numeric example (one latent dimension)

Suppose the encoder outputs μ = 0.5 and log σ² = −0.4 for one dimension.

```
σ² = e^(−0.4) ≈ 0.6703
σ  = √0.6703  ≈ 0.8187

KL = −½ (1 + (−0.4) − 0.5² − 0.6703)
   = −½ (1 − 0.4 − 0.25 − 0.6703)
   = −½ (−0.3203)
   ≈ 0.1602 nats
```

With a sampled ε = 1.2:

```
z = 0.5 + 0.8187 × 1.2 ≈ 1.4824
```

For a single pixel with target x = 1 and decoder output x̂ = 0.9:

```
BCE = −[1 · log 0.9 + 0 · log 0.1] = −log 0.9 ≈ 0.1054
```

The loss for this toy case is 0.1054 + 0.1602 ≈ 0.2656. In training, these terms are summed over all 784 pixels and *d* latent dimensions (12 for the baseline), then averaged over the batch.

#### Step 6: Training loop

```
for epoch in 1..20:
    for x in batches(train_set, size=128):
        μ, log σ² = encoder(x)
        z         = μ + exp(0.5·log σ²) ⊙ ε,   ε ~ 𝒩(0, I)
        x̂         = decoder(z)
        loss      = BCE(x̂, x) + KL(μ, log σ²)
        loss.backward(); adam.step(); adam.zero_grad()
```

#### Step 7: Generating new samples

After training, discard the encoder. Then sample z ~ 𝒩(0, I) and pass it through the decoder to produce new images.
