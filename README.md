# Variational-Autoencoder

A Variational Autoencoder (VAE) learns a probabilistic latent representation of data. The encoder maps an input to a distribution over a latent space, and the decoder reconstructs the input from a sample of that distribution. Training maximises the Evidence Lower Bound (ELBO).

---

## Appendix A: Settings and Working

### A.1 Default settings

The table lists the default configuration, a standard VAE setup for MNIST. Change the values here if your experiments used different ones.

| Setting | Value |
|---|---|
| Dataset | MNIST (60,000 train / 10,000 test, 28×28 grayscale) |
| Input preprocessing | Pixels scaled to [0, 1], flattened to 784 |
| Encoder | 784 → 400 (ReLU) → two heads: μ (20), log σ² (20) |
| Latent dimension *d* | 20 |
| Decoder | 20 → 400 (ReLU) → 784 (Sigmoid) |
| Prior p(z) | 𝒩(0, I) |
| Reconstruction loss | Binary cross-entropy, summed over pixels |
| Regulariser | KL divergence, closed form, β = 1 |
| Optimiser | Adam, learning rate 1 × 10⁻³ (β₁ = 0.9, β₂ = 0.999) |
| Batch size | 128 |
| Epochs | 20 |
| Weight initialisation | Framework default (Kaiming uniform for linear layers) |
| Random seed | 42 |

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

The loss for this toy case is 0.1054 + 0.1602 ≈ 0.2656. In training, these terms are summed over all 784 pixels and 20 latent dimensions, then averaged over the batch.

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
