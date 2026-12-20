"""Infinite samplers for training, including cloud-morphology stratification.

All samplers share the slot geometry of physicsnemo's ``InfiniteSampler``: a
global slot counter ``idx`` is sharded round-robin over DDP ranks
(``idx % num_replicas == rank``) and global batch ``g`` covers slots
``[g*B, (g+1)*B)``. The emitted stream is a pure function of (seed, idx):
resuming fast-forwards via ``start_idx``, and the global stream does not
depend on world size or per-GPU batch size for a fixed global batch size.

:class:`StratifiedInfiniteSampler` ("guarantee" mode) guarantees at least
``samples_per_class`` samples of each configured (rare) cloud-morphology
class in every global batch; every other slot is filled from an epoch-style
shuffled permutation of the whole dataset. Guaranteed slots consume
(override) their permutation element, a different random subset each cycle.

:class:`BalancedInfiniteSampler` ("balanced" mode) splits every global batch
as evenly as possible over the configured classes plus an implicit
"unclassified" group (tiles without a configured label). Remainder slots go
to a random subset of groups each batch, keeping long-run group frequencies
equal.

Labels come from a ``cloud_morphology_labels.nc`` file with variables
``tile_index`` (tile), ``label`` (tile; index into ``class_name``, -1 =
unclassified) and coordinate ``class_name`` (class).
"""

import logging
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
import xarray as xr
from physicsnemo.utils.diffusion import InfiniteSampler

logger = logging.getLogger(__name__)

# Distinct salts so the three random streams never collide.
_CYCLE_SALT = 0x51DE
_BATCH_SALT = 0xB47C
_CLASS_SALT = 0xC1A5

UNCLASSIFIED = -1
WU_CLASSES = [
    "solid_stratus",
    "closed_mcc",
    "open_mcc",
    "disorganized_mcc",
    "clustered_cumulus",
    "suppressed_cumulus",
]
RARE_WU_CLASSES = ["solid_stratus", "closed_mcc", "open_mcc", "disorganized_mcc"]


def _load_dataset_labels(dataset, dataset_len, labels_path):
    """Per-dataset-position labels from a cloud-morphology labels file.

    Returns ``(ds_labels, file_class_names)`` where ``ds_labels[i]`` is the
    label id of ``dataset[i]`` (UNCLASSIFIED for tiles without a class).
    """
    labels_path = Path(labels_path)
    if not labels_path.exists():
        raise FileNotFoundError(f"Labels file not found: {labels_path}")
    with xr.open_dataset(labels_path) as ds:
        tile_index = ds.tile_index.values
        label = ds.label.values
        file_class_names = [str(c) for c in ds.class_name.values]

    valid_ixs = getattr(dataset, "valid_ixs", None)
    if valid_ixs is None:
        valid_ixs = np.arange(dataset_len)
    else:
        valid_ixs = np.asarray(valid_ixs)
        if len(valid_ixs) != dataset_len:
            raise ValueError(
                f"dataset.valid_ixs has {len(valid_ixs)} entries but len(dataset) is {dataset_len}."
            )

    label_of_tile = np.full(
        max(int(tile_index.max()), int(valid_ixs.max())) + 1, UNCLASSIFIED, dtype=np.int16
    )
    label_of_tile[tile_index] = label
    missing = ~np.isin(valid_ixs, tile_index)
    if missing.any():
        raise ValueError(
            f"{missing.sum()} of {len(valid_ixs)} dataset tiles have no row in "
            f"{labels_path} (e.g. tile indices {valid_ixs[missing][:5].tolist()}). "
            f"Recompute the labels file for this dataset directory."
        )
    return label_of_tile[valid_ixs], file_class_names


def _check_geometry(dataset, rank, num_replicas, global_batch_size):
    if len(dataset) == 0:
        raise ValueError("Dataset is empty.")
    if not 0 <= rank < num_replicas:
        raise ValueError(f"rank {rank} not in [0, {num_replicas}).")
    if global_batch_size % num_replicas != 0:
        raise ValueError(
            f"global_batch_size {global_batch_size} not divisible by num_replicas {num_replicas}."
        )


class StratifiedInfiniteSampler(torch.utils.data.Sampler):
    """Infinite sampler guaranteeing rare classes in every global batch."""

    def __init__(
        self,
        dataset,
        labels_path,
        class_names,
        global_batch_size: int,
        rank: int = 0,
        num_replicas: int = 1,
        seed: int = 0,
        start_idx: int = 0,
        samples_per_class: int = 1,
    ):
        _check_geometry(dataset, rank, num_replicas, global_batch_size)
        if samples_per_class < 1:
            raise ValueError(f"samples_per_class {samples_per_class} must be >= 1.")
        if global_batch_size < len(class_names) * samples_per_class:
            raise ValueError(
                f"global_batch_size {global_batch_size} smaller than the number of "
                f"guaranteed slots ({len(class_names)} classes * {samples_per_class} "
                f"samples_per_class)."
            )

        self.dataset_len = len(dataset)
        self.class_names = list(class_names)
        self.global_batch_size = global_batch_size
        self.samples_per_class = samples_per_class
        self.rank = rank
        self.num_replicas = num_replicas
        self.seed = seed
        self.start_idx = start_idx

        self.class_indices = self._build_class_indices(dataset, labels_path)
        too_small = {
            name: len(ixs)
            for name, ixs in zip(self.class_names, self.class_indices, strict=True)
            if len(ixs) < samples_per_class
        }
        if too_small:
            raise ValueError(
                f"samples_per_class={samples_per_class} exceeds the dataset population "
                f"of classes {too_small}."
            )
        if rank == 0:
            counts = {
                n: len(ixs) for n, ixs in zip(self.class_names, self.class_indices, strict=True)
            }
            logger.info(
                f"StratifiedInfiniteSampler: {self.dataset_len} samples, "
                f"global_batch_size={global_batch_size}, seed={seed}, "
                f"samples_per_class={samples_per_class}, per-class counts: {counts}"
            )

    def _build_class_indices(self, dataset, labels_path):
        ds_labels, file_class_names = _load_dataset_labels(dataset, self.dataset_len, labels_path)
        unknown = [n for n in self.class_names if n not in file_class_names]
        if unknown:
            raise ValueError(
                f"Classes {unknown} not in labels file (available: {file_class_names})."
            )
        class_indices = []
        for name in self.class_names:
            ixs = np.flatnonzero(ds_labels == file_class_names.index(name))
            if len(ixs) == 0:
                raise ValueError(f"Class {name!r} has no samples in this dataset.")
            class_indices.append(ixs)
        return class_indices

    def _batch_assignment(self, g):
        """Slot offsets within batch g carrying the guaranteed classes:
        ``{slot_offset: dataset_index}``, identical on all ranks."""
        m = self.samples_per_class
        rng = np.random.default_rng([self.seed, _BATCH_SALT, g])
        positions = rng.choice(
            self.global_batch_size, size=len(self.class_indices) * m, replace=False
        )
        assignment = {}
        for k, ixs in enumerate(self.class_indices):
            n_k = len(ixs)
            # Batch g consumes elements [g*m, (g+1)*m) of the class-k
            # permutation stream.
            epoch = perm = None
            for j in range(m):
                e, offset = divmod(g * m + j, n_k)
                if e != epoch:
                    epoch = e
                    perm = np.random.default_rng([self.seed, _CLASS_SALT, k, epoch]).permutation(
                        n_k
                    )
                assignment[int(positions[k * m + j])] = int(ixs[perm[offset]])
        return assignment

    def __iter__(self) -> Iterator[int]:
        n = self.dataset_len
        b = self.global_batch_size
        idx = self.start_idx
        cycle = batch = -1
        perm = assignment = None
        while True:
            if idx % self.num_replicas == self.rank:
                if idx // n != cycle:
                    cycle = idx // n
                    perm = np.random.default_rng([self.seed, _CYCLE_SALT, cycle]).permutation(n)
                if idx // b != batch:
                    batch = idx // b
                    assignment = self._batch_assignment(batch)
                slot = idx - batch * b
                yield assignment.get(slot, int(perm[idx % n]))
            idx += 1


class BalancedInfiniteSampler(torch.utils.data.Sampler):
    """Infinite sampler with (near-)equal per-class counts in every global batch."""

    def __init__(
        self,
        dataset,
        labels_path,
        class_names,
        global_batch_size: int,
        rank: int = 0,
        num_replicas: int = 1,
        seed: int = 0,
        start_idx: int = 0,
    ):
        _check_geometry(dataset, rank, num_replicas, global_batch_size)
        self.dataset_len = len(dataset)
        self.global_batch_size = global_batch_size
        self.rank = rank
        self.num_replicas = num_replicas
        self.seed = seed
        self.start_idx = start_idx

        self.group_names, self.group_indices = self._build_group_indices(
            dataset, labels_path, list(class_names)
        )
        if global_batch_size < len(self.group_names):
            raise ValueError(
                f"global_batch_size {global_batch_size} smaller than the number of "
                f"balanced groups ({len(self.group_names)})."
            )
        if rank == 0:
            counts = {
                n: len(ixs) for n, ixs in zip(self.group_names, self.group_indices, strict=True)
            }
            logger.info(
                f"BalancedInfiniteSampler: {self.dataset_len} samples, "
                f"global_batch_size={global_batch_size}, seed={seed}, per-group counts: {counts}"
            )

    def _build_group_indices(self, dataset, labels_path, class_names):
        ds_labels, file_class_names = _load_dataset_labels(dataset, self.dataset_len, labels_path)
        unknown = [n for n in class_names if n not in file_class_names]
        if unknown:
            raise ValueError(
                f"Classes {unknown} not in labels file (available: {file_class_names})."
            )
        group_names = list(class_names)
        group_indices = []
        for name in group_names:
            ixs = np.flatnonzero(ds_labels == file_class_names.index(name))
            if len(ixs) == 0:
                raise ValueError(f"Class {name!r} has no samples in this dataset.")
            group_indices.append(ixs)

        class_ids = [file_class_names.index(n) for n in class_names]
        unclassified = np.flatnonzero(~np.isin(ds_labels, class_ids))
        if len(unclassified) > 0:
            group_names.append("unclassified")
            group_indices.append(unclassified)
        else:
            logger.info(
                "BalancedInfiniteSampler: all tiles belong to the configured classes; "
                "no 'unclassified' group."
            )
        return group_names, group_indices

    def _batch_assignment(self, g):
        """Slot -> dataset index array for global batch g (same on all ranks).

        Each group contributes q = B // n_groups samples from epoch-style
        without-replacement permutation streams; the r = B % n_groups
        remainder slots go to a random subset of groups. Slot positions are
        shuffled so class does not correlate with DDP rank.
        """
        n_groups = len(self.group_indices)
        q, r = divmod(self.global_batch_size, n_groups)
        rng = np.random.default_rng([self.seed, _BATCH_SALT, g])
        extra = rng.choice(n_groups, size=r, replace=False)

        samples = []
        for k, ixs in enumerate(self.group_indices):
            n_k = len(ixs)
            perms = {}
            for j in range(q):
                epoch, offset = divmod(q * g + j, n_k)
                if epoch not in perms:
                    perms[epoch] = np.random.default_rng(
                        [self.seed, _CLASS_SALT, k, epoch]
                    ).permutation(n_k)
                samples.append(int(ixs[perms[epoch][offset]]))
        for k in extra:
            ixs = self.group_indices[k]
            samples.append(int(ixs[rng.integers(len(ixs))]))

        return np.asarray(samples)[rng.permutation(self.global_batch_size)]

    def __iter__(self) -> Iterator[int]:
        b = self.global_batch_size
        idx = self.start_idx
        batch = -1
        assignment = None
        while True:
            if idx % self.num_replicas == self.rank:
                if idx // b != batch:
                    batch = idx // b
                    assignment = self._batch_assignment(batch)
                yield int(assignment[idx - batch * b])
            idx += 1


def make_sampler(
    dataset,
    rank: int = 0,
    world_size: int = 1,
    seed: int = 0,
    start_idx: int = 0,
    shuffle: bool = True,
    stratified: dict | None = None,
) -> torch.utils.data.Sampler:
    """Build the infinite training sampler.

    ``stratified`` (optional) selects a morphology-stratified sampler with keys
    ``mode`` (``"guarantee"`` or ``"balanced"``), ``labels_path``, ``classes``
    (default: the rare Wu classes for "guarantee", all six for "balanced"),
    ``global_batch_size`` and, for "guarantee", ``samples_per_class``. Without
    it, physicsnemo's ``InfiniteSampler`` is used.
    """
    if not stratified:
        return InfiniteSampler(
            dataset=dataset,
            rank=rank,
            num_replicas=world_size,
            seed=seed,
            start_idx=start_idx,
            shuffle=shuffle,
        )
    mode = stratified.get("mode", "guarantee")
    common = dict(
        dataset=dataset,
        labels_path=stratified["labels_path"],
        global_batch_size=stratified["global_batch_size"],
        rank=rank,
        num_replicas=world_size,
        seed=seed,
        start_idx=start_idx,
    )
    if mode == "guarantee":
        return StratifiedInfiniteSampler(
            class_names=stratified.get("classes") or RARE_WU_CLASSES,
            samples_per_class=stratified.get("samples_per_class", 1),
            **common,
        )
    if mode == "balanced":
        if stratified.get("samples_per_class", 1) != 1:
            raise ValueError("samples_per_class only applies to mode 'guarantee'.")
        return BalancedInfiniteSampler(
            class_names=stratified.get("classes") or WU_CLASSES, **common
        )
    raise ValueError(f"stratified mode must be 'guarantee' or 'balanced', got {mode!r}")


def make_data_iterator(
    dataset,
    batch_size: int,
    rank: int = 0,
    world_size: int = 1,
    seed: int = 0,
    start_idx: int = 0,
    shuffle: bool = True,
    stratified: dict | None = None,
    **loader_kwargs,
) -> Iterator:
    """Infinite DataLoader iterator over ``dataset``.

    Rebuilding it with ``start_idx`` = images seen so far resumes the sample
    stream exactly (used for checkpoint resume and worker recycling).
    """
    sampler = make_sampler(dataset, rank, world_size, seed, start_idx, shuffle, stratified)
    return iter(
        torch.utils.data.DataLoader(
            dataset=dataset, sampler=sampler, batch_size=batch_size, **loader_kwargs
        )
    )


def shutdown_data_iterator(iterator: Iterator) -> None:
    """Stop the worker processes of a DataLoader iterator now (no-op without workers)."""
    shutdown = getattr(iterator, "_shutdown_workers", None)
    if shutdown is not None:
        shutdown()
