# Dataset preprocessing

Standalone scripts that build a tile dataset in the layout read by
`cloudflow-train` / `cloudflow-generate` (`cloudflow.data.TileDataset`) from
raw MODIS granules, ERA5 and CAMS. They import `cloudflow` and need the
`preprocessing` extra:

```bash
pip install "cloudflow[preprocessing]"
# Destriping of the thermal bands (on by default, as for the released model)
# needs the separately distributed, GPL-licensed modis-destripe package:
pip install modis-destripe
```

Run them from this directory (`python preprocessing/<script>.py --help`). All
steps run on a single machine with a process pool (`--num-workers`).

## Inputs

* MODIS Aqua L1B granules (`MYD021KM`, collection 6.1) and the matching cloud
  products (`MYD06_L2`) in sibling directories,
  `<root>/MYD021KM/collection61/YYYY/MM/DD/*.hdf` and
  `<root>/MYD06_L2/collection61/YYYY/MM/DD/*.hdf` (the layout of the CEDA
  archive). Missing L2 granules are downloaded from LAADS DAAC if
  `LAADS_TOKEN` is set.
* ERA5 on pressure levels from the public ARCO-ERA5 zarr store
  (`gs://gcp-public-data-arco-era5/...`, anonymous access).
* CAMS EAC4 total aerosol optical depth at 550 nm from the Atmosphere Data
  Store (`download_cams_eac4.py`; needs an ADS account and `~/.adsapirc`).

## Reproducing the released dataset

The released model was trained on `train_modis_large` (1,000,000 tiles of
256 x 256 pixels, 2003-2010), validated on `val_modis_large` (10,000 tiles,
2015-2019) and tested on `test_modis_large` (10,000 tiles, 2020-2025). Their
split CSVs are published on Hugging Face; the tile index of a row is its row
number.

```bash
python preprocessing/download_splits.py --repo-id <repo> --output-dir splits
SPLIT=splits/val.csv; DATA=data/val_modis_large

python preprocessing/create_modis_tile.py --tile-csv $SPLIT --output-dir $DATA --sharded
python preprocessing/create_modis_l2_clouds.py --tile-csv $SPLIT --output-dir $DATA
python preprocessing/era5_for_modis_tiles.py --tile-dir $DATA --start-ix 0 --end-ix 9999
python preprocessing/download_cams_eac4.py --years 2015 2016 2017 2018 2019 --output-dir cams/raw
python preprocessing/download_cams_eac4.py --years 2015 2016 2017 2018 2019 --output-dir cams/raw \
    --consolidate cams/eac4_aod550.zarr
python preprocessing/cams_for_modis_tiles.py --tile-dir $DATA --tile-csv $SPLIT --cams-store cams/eac4_aod550.zarr
# Morphology labels for the stratified sampler (training set only):
python cloud_morphology/compute_classifiable_flags.py --tiles-dir $DATA
python cloud_morphology/predict_cloud_morphology.py --tiles-dir $DATA
```

Normalization statistics (only needed to retrain from scratch; the statistics
of the released model are bundled with cloudflow) are computed on the training
set with `compute_tile_stats.py`, `compute_l2_stats.py`, `compute_era5_stats.py`
and `compute_cams_stats.py`.

Differences from the released tiles:

* **ERA5.** The released tiles were built from the BADC ERA5 archive (model
  levels interpolated to pressure levels, and for 2000-2006 the ERA5.1
  rerun); this script reads the pressure-level fields of ARCO-ERA5.
  `vertical_velocity` is identical, the other variables differ slightly
  (normalized differences up to ~3e-3, mostly in the stratosphere; SST up to
  ~5e-4 K).
* Everything else (radiances with destriping, angles, land mask, L2 cloud
  properties, CAMS AOD, the pixel-to-ERA5-cell mapping) is reproduced exactly.

## Building a new dataset

1. `create_tile_csv.py`: candidate tiles of every granule of one day (one CSV
   per day). Flags of the released splits: `--tile-size 256
   --max-zenith-angle 40 --filter-land --daytime-only --max-solar-zenith 81.4`.
   The released splits were afterwards repaired: tiles with a pixel poleward
   of 60 deg, a solar zenith angle above 70 deg, or a NaN ERA5 sea surface
   temperature (land, sea ice) were replaced. Apply these filters directly
   with `--max-solar-zenith 70 --max-abs-latitude 60 --era5-sst-zarr`.
2. `combine_csvs.py`: combine the per-day CSVs of a year / month range.
3. `enrich_tile_csv_l2.py`: append per-tile L2 metadata (cloud mask counts,
   ISCCP class histogram) used by the split filters.
4. `train_test_csvs.py`: filtered, stratified train/(val/)test splits (tropics
   vs extratropics, cloudy fraction, optional ISCCP filters); the row index
   becomes the tile index.
5. `create_modis_tile.py`: `{idx}.nc` (radiances of bands 1, 3, 4, 29, 31, 32,
   latitude/longitude, sensor/solar zenith angles, land mask; rotated by 180
   deg so that north-west is at [0, 0]; thermal bands destriped unless
   `--no-destripe`). `--sharded` stores tiles in subdirectories of 10,000
   (recommended for large datasets; `shard_tile_dir.py` converts a flat
   directory).
6. `create_modis_l2_clouds.py`: `{idx}_clouds.nc` (cloud top temperature,
   pressure and height, optical thickness, water path, cloud mask category).
7. `era5_for_modis_tiles.py`: `{idx}_era5.nc` (ERA5 columns on the nearest
   ERA5 cells of the pixels, at the observation time floored to the hour, and
   the pixel-to-cell mapping `new_indices`).
8. `download_cams_eac4.py` + `cams_for_modis_tiles.py`: `{idx}_cams.nc` (EAC4
   AOD on the 0.75 deg cells containing the ERA5 cells, linear in time between
   the bracketing 3-hourly analyses).
9. Statistics: `compute_tile_stats.py` (MODIS band min/max),
   `compute_l2_stats.py`, `compute_era5_stats.py`, `compute_cams_stats.py`;
   pass them to training with `dataset.*_stats_path`.
10. Morphology labels (training set, for `training.stratified_sampling`):
    `cloud_morphology/compute_classifiable_flags.py` then
    `cloud_morphology/predict_cloud_morphology.py`, which writes
    `cloud_morphology_labels.nc` into the tile directory. The Wu et al. (2025)
    classifier weights (CC-BY-4.0) are downloaded from Zenodo on first use.
    `predict_cloud_morphology.py --samples-nc` classifies the truth and
    predictions of a samples file of `cloudflow-generate`.
