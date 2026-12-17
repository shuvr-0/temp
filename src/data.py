"""Fashion-MNIST loading and the fixed train/validation split (README A.1)."""
import torch
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, transforms

IMAGE_SIZE = 28          # images are used at their native 28 x 28
INPUT_DIM = IMAGE_SIZE * IMAGE_SIZE
VAL_SIZE = 5_000
SPLIT_SEED = 1345        # the split is always made with this seed, whatever the run seed


def load_datasets(root="data"):
    """Return (train, val, test). ToTensor scales pixels from 0..255 to [0, 1]."""
    tf = transforms.ToTensor()
    full_train = datasets.FashionMNIST(root, train=True, download=True, transform=tf)
    test = datasets.FashionMNIST(root, train=False, download=True, transform=tf)
    gen = torch.Generator().manual_seed(SPLIT_SEED)
    train, val = random_split(full_train, [len(full_train) - VAL_SIZE, VAL_SIZE], generator=gen)
    return train, val, test


def make_loaders(batch_size, seed, root="data", quick=False):
    """Loaders for train, val and test. The training order depends on the run seed.

    With quick=True only the first 5,000 training and 1,000 validation images are
    used, so a full pipeline run fits in a few minutes on a CPU.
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
