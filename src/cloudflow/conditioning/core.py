"""Conditioning dataclass and constructors."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import torch

from ..checkpoint import DataInfo, load_data_info
from ..normalization import (
    load_cams_stats,
    load_era5_stats,
    load_modis_stats,
    normalization_constants,
    normalize_cams,
    normalize_era5,
    normalize_modis,
    resolve_l2_bounds,
)
from .cams import AOD_VARIABLE, cams_on_era5_cells, open_cams
from .era5 import ARCO_ERA5_URL, ERA5Columns, load_era5_data
from .modis import load_modis_data


@dataclass
class Conditioning:
    """A single ERA5 (+ CAMS + metadata) conditioning context bound to a target grid.

    Attributes
    ----------
    y_lr
        Normalised conditioning tensor, shape ``(1, C_in, H, W)`` on the
        target device. Channel order is ``[ERA5 vars × levels (variable-major),
        ERA5 surface variables, CAMS variables, MODIS metadata...]``; all but
        the metadata channels are constant within ERA5 cells.
    era52modis
        Long tensor of shape ``(H*W,)`` mapping each MODIS pixel to its
        nearest unique ERA5 cell, used by the compact ERA5 attention.
    latitude, longitude
        Target-grid coordinates as ``(H, W)`` numpy arrays. Optional but
        recommended; written to the output NetCDF.
    image_shape
        ``(H, W)`` — convenience accessor that always matches ``y_lr``.
    timestamp
        Optional observation timestamp string.
    era5_variables
        Names of the ERA5 variables present in ``y_lr``, in order.
    era5_levels
        Pressure levels (hPa) present in ``y_lr``, in order.
    metadata_channels
        Names of the surface metadata channels appended after ERA5, in order.
    truth
        Optional ground-truth MODIS L1 tensor (normalised), shape
        ``(1, C_l1, H, W)`` — when available, written to the output for
        comparison.
    solar_zenith_angle, land_mask
        Optional auxiliary ``(H, W)`` numpy arrays written to the output.
    data_info
        Metadata of the checkpoint the conditioning was built for; required
        by :func:`cloudflow.sample`.
    normalization
        Normalization constants of the outputs and compact inputs (the
        arguments of
        :meth:`cloudflow.generation.SamplesNetCDFWriter.write_normalization`);
        set by the constructors, used to write the output file.
    """

    y_lr: torch.Tensor
    era52modis: torch.Tensor | None = None
    latitude: np.ndarray | None = None
    longitude: np.ndarray | None = None
    timestamp: str | None = None
    era5_variables: list[str] = field(default_factory=list)
    era5_levels: list[int] = field(default_factory=list)
    metadata_channels: list[str] = field(default_factory=list)
    truth: torch.Tensor | None = None
    solar_zenith_angle: np.ndarray | None = None
    land_mask: np.ndarray | None = None
    data_info: DataInfo | None = None
    normalization: tuple | None = None

    @property
    def image_shape(self) -> tuple[int, int]:
        return tuple(self.y_lr.shape[-2:])

    def check_compatible(self, model: torch.nn.Module) -> None:
        """Validate that this conditioning matches the model's expectations.

        Raises ``ValueError`` if the conditioning grid size differs from the
        model's training patch size (cloudflow does not patch internally), or
        if the channel count of ``y_lr`` does not match ``model.img_in_channels``.
        """
        expected_hw = (int(model.img_shape_y), int(model.img_shape_x))
        if self.image_shape != expected_hw:
            raise ValueError(
                f"Conditioning grid {self.image_shape} does not match model "
                f"patch size {expected_hw}. cloudflow generates one patch at "
                f"a time — please crop the conditioning to the model size."
            )
        if hasattr(model, "img_in_channels") and self.y_lr.shape[1] != model.img_in_channels:
            raise ValueError(
                f"Conditioning has {self.y_lr.shape[1]} channels but model "
                f"expects {model.img_in_channels}."
            )

    # ------------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------------

    @classmethod
    def from_columns(
        cls,
        data_info: DataInfo,
        era5: ERA5Columns,
        cams: np.ndarray | None = None,
        metadata: dict[str, np.ndarray] | None = None,
        radiances: np.ndarray | None = None,
        latitude: np.ndarray | None = None,
        longitude: np.ndarray | None = None,
        timestamp: str | None = None,
        modis_stats_path: str | None = None,
        era5_stats_path: str | None = None,
        cams_stats_path: str | None = None,
    ) -> Conditioning:
        """Build a Conditioning from raw (physical) inputs on a MODIS crop.

        Normalizes exactly as the training data loader does.

        Parameters
        ----------
        era5
            ERA5 columns (pressure-level, then surface variables of
            ``data_info``) on the unique cells under the crop.
        cams
            (V_cams, P) raw CAMS values on the same cells; required if
            ``data_info.cams_variables``.
        metadata
            (H, W) per-pixel arrays: ``solar_zenith_angle`` (radians) and
            ``land_mask``; required if ``data_info.load_modis_metadata``.
        radiances
            Optional (C_l1, H, W) MODIS L1 radiances of ``data_info.output_bands``
            (the ground truth).
        *_stats_path
            Normalization statistics; the bundled statistics by default.
        """
        H, W = latitude.shape if latitude is not None else (data_info.crop_size,) * 2
        if era5.era52modis.shape != (H * W,):
            raise ValueError(f"era52modis has shape {era5.era52modis.shape}, expected ({H * W},)")
        values = np.asarray(era5.values)
        if values.shape[0] != data_info.n_era5_channels:
            raise ValueError(
                f"{values.shape[0]} ERA5 channels, data_info expects {data_info.n_era5_channels}"
            )
        if not np.isfinite(values).all():
            bad = [
                ch["name"]
                for ch, row in zip(data_info.input_channels(), values, strict=False)
                if not np.isfinite(row).all()
            ]
            raise ValueError(
                f"Non-finite ERA5 inputs in {bad}. The model was trained on tiles with finite "
                f"inputs only (e.g. sea_surface_temperature is undefined over land): choose a "
                f"crop over the ocean."
            )
        era5_stats = load_era5_stats(
            data_info.era5_variables,
            data_info.era5_levels,
            data_info.era5_surface_variables,
            stats_path=era5_stats_path,
        )
        compact = normalize_era5(values, era5_stats)
        cams_stats = None
        if data_info.cams_variables:
            if cams is None:
                raise ValueError(
                    f"The model is conditioned on CAMS {data_info.cams_variables}: pass the "
                    f"CAMS values"
                )
            cams_stats = load_cams_stats(data_info.cams_variables, stats_path=cams_stats_path)
            cams_norm = normalize_cams(np.asarray(cams), data_info.cams_variables, cams_stats)
            compact = np.concatenate([compact, cams_norm], axis=0)
        compact = compact.astype(np.float32)

        parts = [compact[:, era5.era52modis].reshape(-1, H, W)]
        metadata = metadata or {}
        if data_info.load_modis_metadata:
            sources = {
                "cos_solar_zenith_angle": lambda: np.cos(metadata["solar_zenith_angle"]),
                "land_mask": lambda: metadata["land_mask"],
            }
            parts += [
                sources[name]().astype(np.float32)[None] for name in data_info.metadata_channels
            ]
        y_lr = torch.from_numpy(np.concatenate(parts, axis=0)).unsqueeze(0)

        modis_stats = load_modis_stats(data_info.output_bands, stats_path=modis_stats_path)
        normalization = normalization_constants(
            data_info,
            modis_stats,
            resolve_l2_bounds(data_info.l2_bounds),
            era5_stats,
            cams_stats,
        )
        truth = None
        if radiances is not None:
            truth = torch.from_numpy(
                normalize_modis(radiances, modis_stats).astype(np.float32)
            ).unsqueeze(0)

        return cls(
            y_lr=y_lr,
            era52modis=torch.from_numpy(np.asarray(era5.era52modis)).long(),
            latitude=latitude,
            longitude=longitude,
            timestamp=timestamp,
            era5_variables=list(data_info.era5_variables),
            era5_levels=list(data_info.era5_levels),
            metadata_channels=data_info.metadata_channels,
            truth=truth,
            solar_zenith_angle=metadata.get("solar_zenith_angle"),
            land_mask=metadata.get("land_mask"),
            data_info=data_info,
            normalization=normalization,
        )

    @classmethod
    def from_modis_hdf(
        cls,
        hdf_path: str,
        data_info: DataInfo | str | Path,
        bounds: tuple[int, int, int, int],
        cams_path: str | Path | None = None,
        destripe: bool = True,
        zarr_url: str = ARCO_ERA5_URL,
        zarr_storage_options: dict | None = None,
        modis_stats_path: str | None = None,
        era5_stats_path: str | None = None,
        cams_stats_path: str | None = None,
    ) -> Conditioning:
        """Build a Conditioning by ingesting MODIS and fetching ERA5 (and CAMS).

        Reads a MODIS L1B HDF granule, crops it to
        ``bounds = (x_min, x_max, y_min, y_max)`` and rotates the crop by 180
        degrees (as the training tiles), fetches ERA5 from the ARCO-ERA5 zarr
        store at the observation time floored to the hour, and assigns every
        pixel its nearest ERA5 cell. Models conditioned on CAMS aerosol optical
        depth need the CAMS EAC4 analyses bracketing the observation time in
        ``cams_path`` (a netCDF file from the Atmosphere Data Store, e.g. from
        :func:`cloudflow.conditioning.download_cams_eac4`, or a Zarr store).

        ``data_info`` may be a :class:`DataInfo` or a path to a
        ``data_info.yaml`` file. Everything that depends on the trained model
        (ERA5 variables, levels and surface variables, CAMS variables, MODIS
        bands, metadata channels) comes from there.

        The crop must lie over the ocean if the model uses sea surface
        temperature.

        With ``destripe`` (default) the thermal bands of the ground truth
        (``truth``) are destriped as in the training tiles of the released
        model; this needs the separate GPL-licensed ``modis-destripe``
        package. The conditioning does not depend on the radiances.
        """
        if not isinstance(data_info, DataInfo):
            data_info = load_data_info(data_info)
        unsupported = set(data_info.cams_variables) - {AOD_VARIABLE}
        if unsupported:
            raise NotImplementedError(f"CAMS variables {sorted(unsupported)} are not supported")
        if data_info.cams_variables and cams_path is None:
            raise ValueError(
                f"The model is conditioned on CAMS {data_info.cams_variables}: pass cams_path, "
                f"a CAMS EAC4 file covering the observation time"
            )

        x_min, x_max, y_min, y_max = bounds
        crop_shape = (y_max - y_min, x_max - x_min)
        expected = (data_info.crop_size, data_info.crop_size)
        if crop_shape != expected:
            raise ValueError(
                f"bounds produce a crop of shape {crop_shape} (y, x) but the "
                f"model expects {expected} (square crop_size={data_info.crop_size}). "
                f"Adjust bounds so that both side lengths equal crop_size."
            )

        modis_ds, timestamp = load_modis_data(
            hdf_path, bounds, data_info.output_bands, destripe=destripe
        )
        latitude = modis_ds.latitude.values
        longitude = modis_ds.longitude.values
        era5 = load_era5_data(
            timestamp,
            latitude,
            longitude,
            data_info.era5_variables,
            data_info.era5_levels,
            data_info.era5_surface_variables,
            zarr_url=zarr_url,
            zarr_storage_options=zarr_storage_options,
        )
        cams = None
        if data_info.cams_variables:
            cams_da = open_cams(cams_path)
            cams = cams_on_era5_cells(cams_da, timestamp, era5.latitude, era5.longitude)[None]

        return cls.from_columns(
            data_info,
            era5,
            cams=cams,
            metadata={
                "solar_zenith_angle": modis_ds.solar_zenith_angle.values,
                "land_mask": modis_ds.land_mask.values,
            },
            radiances=modis_ds.Rad.values,
            latitude=latitude,
            longitude=longitude,
            timestamp=timestamp,
            modis_stats_path=modis_stats_path,
            era5_stats_path=era5_stats_path,
            cams_stats_path=cams_stats_path,
        )

    def to(self, device) -> Conditioning:
        """Return a copy with tensors moved to ``device``."""
        return replace(
            self,
            y_lr=self.y_lr.to(device),
            era52modis=None if self.era52modis is None else self.era52modis.to(device),
            truth=None if self.truth is None else self.truth.to(device),
        )
