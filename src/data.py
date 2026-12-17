"""Fashion-MNIST loading and the fixed train/validation split (README A.1)."""
import torch
from torch.utils.data import DataLoader, Subset, TensorDataset, random_split
from torchvision import datasets

IMAGE_SIZE = 28          # images are used at their native 28 x 28
INPUT_DIM = IMAGE_SIZE * IMAGE_SIZE
VAL_SIZE = 5_000
SPLIT_SEED = 1345        # the split is always made with this seed, whatever the run seed


def _as_tensors(ds):
    """Whole split as one float tensor scaled from 0..255 to [0, 1] (same as ToTensor).

    Fashion-MNIST is small (about 190 MB as float32), so holding it in memory
    keeps the GPU busy instead of waiting on per-image Python conversion.
    """
    x = ds.data.unsqueeze(1).float().div_(255.0)    # N x 1 x 28 x 28
    return TensorDataset(x, ds.targets.clone())


def load_datasets(root="data"):
    """Return (train, val, test): 55,000 / 5,000 / 10,000 images."""
    full_train = _as_tensors(datasets.FashionMNIST(root, train=True, download=True))
    test = _as_tensors(datasets.FashionMNIST(root, train=False, download=True))
    gen = torch.Generator().manual_seed(SPLIT_SEED)
    train, val = random_split(full_train, [len(full_train) - VAL_SIZE, VAL_SIZE], generator=gen)
    return train, val, test


def make_loaders(batch_size, seed, root="data", quick=False):
    """Loaders for train, val and test. The training order depends on the run seed.

    With quick=True only the first 5,000 training and 1,000 validation images are
    used, so a full pipeline run fits in a few minutes.
    """
    train, val, test = load_datasets(root)
    if quick:
        train = Subset(train, range(5_000))
        val = Subset(val, range(1_000))
    gen = torch.Generator().manual_seed(seed)
    return (
        DataLoader(train, batch_size=batch_size, shuffle=True, generator=gen),
        DataLoader(val, batch_size=batch_size, shuffle=False),
        DataLoader(test, batch_size=batch_size, shuffle=False),
    )
