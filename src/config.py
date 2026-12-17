"""Experiment settings, read from one YAML file per run (configs/)."""
from dataclasses import dataclass, asdict

import yaml


@dataclass
class Config:
    name: str
    beta: float = 1.0
    latent_dim: int = 12
    seed: int = 1345
    epochs: int = 20
    lr: float = 1e-3
    batch_size: int = 128

    def to_dict(self):
        return asdict(self)


def load_config(path):
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    required = {"name", "beta", "latent_dim", "seed", "epochs", "lr", "batch_size"}
    missing = required - raw.keys()
    if missing:
        raise ValueError(f"{path} is missing: {sorted(missing)}")
    return Config(**raw)
