"""Negative ELBO with a beta weight (README A.2 steps 1, 3 and 4). All values in nats."""
import torch
import torch.nn.functional as F


def kl_per_dim(mu, logvar):
    """Closed-form KL(N(mu, sigma^2) || N(0, 1)) for each latent dimension.

    KL_j = -1/2 * (1 + log sigma_j^2 - mu_j^2 - sigma_j^2); shape batch x latent_dim.
    """
    return -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())


def vae_loss(x_hat, x, mu, logvar, beta=1.0):
    """Return (total, recon, kl, kl_dims).

    recon: Bernoulli negative log-likelihood (binary cross-entropy), summed over
    the 784 pixels of each image. kl: summed over latent dimensions of each image.
    Both are then averaged over the batch. total = recon + beta * kl.
    kl_dims: batch-mean KL of each latent dimension (for collapse diagnostics).
    """
    recon = F.binary_cross_entropy(x_hat, x, reduction="none").flatten(1).sum(1).mean()
    kl_dims_per_image = kl_per_dim(mu, logvar)
    kl = kl_dims_per_image.sum(1).mean()
    total = recon + beta * kl
    return total, recon, kl, kl_dims_per_image.mean(0)
