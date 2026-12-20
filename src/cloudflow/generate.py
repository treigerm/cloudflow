"""Hydra entry point of generation: ``cloudflow-generate`` / ``python -m cloudflow.generate``.

See ``cloudflow/conf/generate.yaml`` for the options.
"""

import hydra
from omegaconf import DictConfig

from .generation import generate


@hydra.main(version_base=None, config_path="conf", config_name="generate")
def main(cfg: DictConfig) -> None:
    generate(cfg)


if __name__ == "__main__":
    main()
