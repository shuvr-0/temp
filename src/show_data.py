"""Look at the raw Fashion-MNIST files (IDX / ubyte format) without the CSVs.

    python -m src.show_data                                   # files in data/FashionMNIST/raw
    python -m src.show_data --dir C:/Users/me/Downloads/archive
    python -m src.show_data --index 0                         # one image at full size, with its pixel values

For each split (train, t10k) it writes three figures to results/data/:
  <split>_grid.png    the first 100 images with their class names
  <split>_classes.png how many images each class has (from the labels file)
  <split>_mean.png    the average image of each class

IDX format: a 4-byte magic number (0x00000803 for images, 0x00000801 for
labels), then the sizes as big-endian 32-bit integers, then one unsigned byte
per pixel or label.
"""
import argparse
import struct
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


def read_idx(path):
    """Read an IDX file into a NumPy array of uint8."""
    data = Path(path).read_bytes()
    zero, dtype, ndim = struct.unpack(">HBB", data[:4])
    if zero != 0 or dtype != 0x08:
        raise ValueError(f"{path} is not an unsigned-byte IDX file")
    shape = struct.unpack(">" + "I" * ndim, data[4:4 + 4 * ndim])
    return np.frombuffer(data, dtype=np.uint8, offset=4 + 4 * ndim).reshape(shape)


def grid(images, labels, path, title, n=100):
    cols = 10
    fig, axes = plt.subplots(n // cols, cols, figsize=(cols * 1.1, n // cols * 1.25))
    for ax, img, lab in zip(axes.flat, images[:n], labels[:n]):
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_title(CLASSES[lab], fontsize=6)
        ax.axis("off")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def class_counts(labels, path, title):
    counts = np.bincount(labels, minlength=10)
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.bar(range(10), counts)
    ax.set_xticks(range(10))
    ax.set_xticklabels(CLASSES, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("images")
    ax.set_title(title, fontsize=10)
    for i, c in enumerate(counts):
        ax.text(i, c, str(c), ha="center", va="bottom", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def class_means(images, labels, path, title):
    fig, axes = plt.subplots(1, 10, figsize=(12, 1.8))
    for c, ax in enumerate(axes):
        ax.imshow(images[labels == c].mean(0), cmap="gray", vmin=0, vmax=255)
        ax.set_title(CLASSES[c], fontsize=7)
        ax.axis("off")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def one_image(images, labels, i, path):
    img = images[i]
    fig, ax = plt.subplots(figsize=(9, 9))
    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    for (r, c), v in np.ndenumerate(img):
        ax.text(c, r, str(v), ha="center", va="center", fontsize=4.5,
                color="black" if v > 128 else "white")
    ax.set_title(f"Training image {i}: {CLASSES[labels[i]]} (pixel values 0-255)", fontsize=10)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", default="data/FashionMNIST/raw", help="folder with the four ubyte files")
    p.add_argument("--out", default="results/data")
    p.add_argument("--index", type=int, help="also draw this training image at full size with its pixel values")
    args = p.parse_args()
    src, out = Path(args.dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for split, name in (("train", "Training set"), ("t10k", "Test set")):
        images = read_idx(src / f"{split}-images-idx3-ubyte")
        labels = read_idx(src / f"{split}-labels-idx1-ubyte")
        print(f"{split}: images {images.shape} {images.dtype}, pixel range {images.min()}-{images.max()}, "
              f"labels {labels.shape}, classes {np.bincount(labels).tolist()}")
        grid(images, labels, out / f"{split}_grid.png", f"{name}: first 100 images")
        class_counts(labels, out / f"{split}_classes.png", f"{name}: images per class")
        class_means(images, labels, out / f"{split}_mean.png", f"{name}: average image of each class")
        if args.index is not None and split == "train":
            one_image(images, labels, args.index, out / f"train_image_{args.index}.png")
    print(f"Figures written to {out}")


if __name__ == "__main__":
    main()
