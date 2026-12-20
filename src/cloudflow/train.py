"""Hydra entry point of training: ``cloudflow-train`` / ``python -m cloudflow.train``.

See ``cloudflow/conf/train.yaml`` for the options. Multi-GPU training runs
one process per GPU, e.g. ``torchrun --nproc_per_node=4 -m cloudflow.train``.
"""

import hydra
from omegaconf import DictConfig

from .training import train


@hydra.main(version_base=None, config_path="conf", config_name="train")
def main(cfg: DictConfig) -> None:
    train(cfg)


if __name__ == "__main__":
    main()
