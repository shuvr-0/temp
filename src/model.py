"""Encoder, decoder and reparameterization (README A.1 architecture, A.2 step 2)."""
import torch
from torch import nn

from .data import INPUT_DIM

HIDDEN = 400


class Encoder(nn.Module):
    """784 -> 400 (ReLU) -> two heads: mu (d) and log sigma^2 (d)."""

    def __init__(self, latent_dim):
        super().__init__()
        self.hidden = nn.Linear(INPUT_DIM, HIDDEN)
        self.mu = nn.Linear(HIDDEN, latent_dim)
        self.logvar = nn.Linear(HIDDEN, latent_dim)

    def forward(self, x):
        h = torch.relu(self.hidden(x.flatten(1)))
        return self.mu(h), self.logvar(h)          # each: batch x latent_dim


class Decoder(nn.Module):
    """d -> 400 (ReLU) -> 784 (Sigmoid), reshaped back to the input image shape."""

    def __init__(self, latent_dim):
        super().__init__()
        self.hidden = nn.Linear(latent_dim, HIDDEN)
        self.out = nn.Linear(HIDDEN, INPUT_DIM)

    def forward(self, z):
        h = torch.relu(self.hidden(z))
        return torch.sigmoid(self.out(h)).view(-1, 1, 28, 28)   # Bernoulli means


def reparameterize(mu, logvar):
    """z = mu + sigma * eps with eps ~ N(0, I).

    The randomness sits in eps, which does not depend on the parameters, so
    gradients flow through mu and sigma back into the encoder. Sampling
    z ~ N(mu, sigma^2) directly would make z a random draw with no
    differentiable path to mu and sigma.
    """
    std = torch.exp(0.5 * logvar)
    eps = torch.randn_like(std)
    return mu + std * eps


class VAE(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = Encoder(latent_dim)
        self.decoder = Decoder(latent_dim)

    def forward(self, x):
        mu, logvar = self.encoder(x)
        z = reparameterize(mu, logvar)
        return self.decoder(z), mu, logvar

    @torch.no_grad()
    def sample(self, n, device="cpu"):
        """Generate n images from the prior z ~ N(0, I)."""
        return self.decoder(torch.randn(n, self.latent_dim, device=device))
