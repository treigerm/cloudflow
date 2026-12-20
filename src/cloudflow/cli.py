"""Thin Typer CLI for cloudflow.

``sample`` wraps the Python API for a MODIS L1B HDF granule; ``download-cams``
fetches the CAMS EAC4 aerosol optical depth it needs. For anything more
elaborate (custom inputs, batched sweeps, plotting), import :mod:`cloudflow`
and write a script. Training and generation on tile datasets are the
``cloudflow-train`` and ``cloudflow-generate`` commands.
"""

from pathlib import Path

import typer

from . import Conditioning, load_model, sample
from .conditioning.cams import download_cams_eac4
from .conditioning.era5 import ARCO_ERA5_URL
from .io import save_samples

app = typer.Typer(add_completion=False, help=__doc__)


def _parse_bounds(s: str):
    parts = [int(x) for x in s.split(",")]
    if len(parts) != 4:
        raise typer.BadParameter("bounds must be 'x_min,x_max,y_min,y_max'")
    return tuple(parts)


@app.command("sample")
def sample_cmd(
    ckpt: str = typer.Option(
        ...,
        help=(
            "Checkpoint: a .mdlus file next to its data_info.yaml, a directory holding "
            "them, or a Hugging Face repo like 'hf://<owner>/<name>'."
        ),
    ),
    modis_hdf: Path = typer.Option(..., help="MODIS L1B HDF granule."),
    bounds: str = typer.Option(..., help="Spatial crop as 'x_min,x_max,y_min,y_max'."),
    out: Path = typer.Option(..., help="Output NetCDF path."),
    cams: Path | None = typer.Option(
        None,
        help=(
            "CAMS EAC4 AOD file (netCDF from the ADS, or Zarr) covering the observation "
            "time; required for models conditioned on CAMS. See 'cloudflow download-cams'."
        ),
    ),
    era5_zarr: str = typer.Option(ARCO_ERA5_URL, help="ERA5 zarr store (ARCO-ERA5 layout)."),
    destripe: bool = typer.Option(
        True,
        help=(
            "Destripe the thermal bands of the truth as in the training tiles (needs the "
            "GPL-licensed modis-destripe package)."
        ),
    ),
    ensembles: int = typer.Option(10, help="Number of ensemble members."),
    steps: int = typer.Option(30, help="ODE integration steps."),
    seed: int | None = typer.Option(None, help="RNG seed for initial noise."),
    device: str = typer.Option("cuda", help="Device: 'cuda' or 'cpu'."),
):
    """Generate flow-matching samples from a MODIS HDF + ERA5 (+ CAMS) conditioning."""
    bounds_t = _parse_bounds(bounds)

    typer.echo(f"Loading model from {ckpt} to {device}")
    model, info = load_model(ckpt, device=device)

    typer.echo(f"Building conditioning from {modis_hdf}")
    cond = Conditioning.from_modis_hdf(
        hdf_path=str(modis_hdf),
        data_info=info,
        bounds=bounds_t,
        cams_path=cams,
        destripe=destripe,
        zarr_url=era5_zarr,
    )

    typer.echo(f"Sampling {ensembles}×{steps}")
    samples = sample(model, cond, num_ensembles=ensembles, num_steps=steps, seed=seed)

    typer.echo(f"Writing {out}")
    save_samples(
        out,
        cond,
        samples,
        attrs={
            "hdf_path": str(modis_hdf),
            "truth_source": "MODIS L1B radiances of hdf_path"
            + (", destriped" if destripe else " (not destriped)"),
            "bounds": bounds,
            "checkpoint": str(ckpt),
            "cams_path": None if cams is None else str(cams),
            "era5_zarr": era5_zarr,
            "num_steps": steps,
            "seed": seed,
        },
    )
    typer.echo("Done.")


@app.command("download-cams")
def download_cams_cmd(
    time: str = typer.Option(..., help="Observation time, e.g. '2018-05-31 17:20'."),
    out: Path = typer.Option(..., help="Output netCDF path."),
):
    """Download the CAMS EAC4 AOD at 550 nm bracketing an observation time from the
    Atmosphere Data Store (needs cdsapi and ADS credentials in ~/.adsapirc)."""
    typer.echo(f"Downloading CAMS EAC4 for {time} to {out}")
    download_cams_eac4(time, out)
    typer.echo("Done.")


if __name__ == "__main__":
    app()
