"""The three required tests, plus a gradient check for the reparameterization.

They use small random images, so they run without downloading Fashion-MNIST.
"""
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.loss import kl_per_dim, vae_loss
from src.model import VAE, reparameterize
from src.train import set_seed, train_one_epoch


def fake_loader(seed, n=256, batch_size=64):
    g = torch.Generator().manual_seed(0)
    x = torch.rand(n, 1, 28, 28, generator=g)
    y = torch.zeros(n, dtype=torch.long)
    return DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=True,
                      generator=torch.Generator().manual_seed(seed))


def test_1_kl_is_zero_at_standard_normal():
    mu = torch.zeros(4, 12)
    logvar = torch.zeros(4, 12)
    assert torch.equal(kl_per_dim(mu, logvar), torch.zeros(4, 12))
    x = torch.rand(4, 1, 28, 28)
    _, _, kl, kl_dims = vae_loss(x, x, mu, logvar)
    assert kl.item() == 0.0 and torch.all(kl_dims == 0)


def test_2_encoder_decoder_and_loss_shapes():
    for d in (3, 12):
        model = VAE(d)
        x = torch.rand(8, 1, 28, 28)
        mu, logvar = model.encoder(x)
        assert mu.shape == (8, d) and logvar.shape == (8, d)
        x_hat = model.decoder(reparameterize(mu, logvar))
        assert x_hat.shape == x.shape
        total, recon, kl, kl_dims = vae_loss(x_hat, x, mu, logvar, beta=1.0)
        assert total.dim() == recon.dim() == kl.dim() == 0     # one number per batch
        assert kl_dims.shape == (d,)
        assert torch.isclose(total, recon + kl)


def first_epoch_loss(seed):
    set_seed(seed)
    model = VAE(12)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    return train_one_epoch(model, fake_loader(seed), opt, beta=1.0, device="cpu")["total"]


def test_3_same_seed_same_first_epoch_loss():
    assert first_epoch_loss(1345) == first_epoch_loss(1345)
    assert first_epoch_loss(1345) != first_epoch_loss(1346)


def test_gradients_reach_encoder_through_reparameterization():
    model = VAE(12)
    x = torch.rand(8, 1, 28, 28)
    x_hat, mu, logvar = model(x)
    vae_loss(x_hat, x, mu, logvar)[0].backward()
    for p in model.encoder.parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0
