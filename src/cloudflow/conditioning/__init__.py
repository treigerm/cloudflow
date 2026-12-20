"""Conditioning inputs for cloudflow.

A :class:`Conditioning` bundles everything the model needs to generate
samples for a given MODIS crop:

* a normalised ``y_lr`` tensor with the ERA5 profiles (variables x pressure
  levels), ERA5 surface variables (e.g. sea surface temperature), CAMS
  variables (aerosol optical depth) and optional per-pixel MODIS metadata;
* an ``era52modis`` index map (nearest ERA5 cell of every pixel) for the
  compact ERA5 attention;
* reference grid coordinates (latitude / longitude) used at output time.

Built via :meth:`Conditioning.from_modis_hdf`, which reads a MODIS HDF
granule, fetches ERA5 from ARCO-ERA5, reads CAMS EAC4 from a user-supplied
file (see :func:`download_cams_eac4`) and colocates everything, or via
:meth:`Conditioning.from_columns` from inputs already on the ERA5 cells.
"""

from .cams import cams_on_era5_cells, download_cams_eac4, open_cams
from .core import Conditioning
from .era5 import ERA5Columns, colocate, load_era5_data

__all__ = [
    "Conditioning",
    "ERA5Columns",
    "cams_on_era5_cells",
    "colocate",
    "download_cams_eac4",
    "load_era5_data",
    "open_cams",
]
