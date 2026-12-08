#!/usr/bin/env python3
"""Effective collision cross section per cell, sigma = 1 / (sqrt(2) n lambda), and a VHS fit per run.

    python campaigns/s1_s6_azimuthal/compute_collision_xsec.py                    # S0 + S1-S6
    python campaigns/s1_s6_azimuthal/compute_collision_xsec.py --runs S4 --rebuild

The solver writes the mean free path lambda of every output cell. Inverting the hard-sphere relation
lambda = 1 / (sqrt(2) n sigma) gives the cross section the solver used in that cell. Against the cell kinetic
temperature this is fitted with the VHS law

    sigma(T) = sigma_ref (T_ref / T)^(omega - 1/2),   ln sigma = ln sigma(T_ref) - (omega - 1/2) ln(T / T_ref)

by least squares in log space over every accepted cell sample (time x altitude x azimuth). A cell sample is
accepted when n, lambda and T are finite and positive and it holds at least --min-particles computational
particles: the output fields are averages over an output interval, so 1/(n lambda) of the averages departs
from sigma(<T>) by a sampling term that grows as the particle count drops (about 1e-4 at 50 particles).

Run files: the individual .npy fields where the folder has them (S6, S0), otherwise the single-run
macro_grids_data.pkl. For S1-S3 this is one ensemble member by default (--source member), not the 10-member
mean the growth analyses use: averaging n and lambda over members before inverting biases sigma, and the
cross section is a per-run solver quantity. --source ensemble uses combined_10runs_macro_grids_data.pkl instead.

The configured collision model is not written to Info/Simulation_Parameters.ascii (it records only
"Collision Type: 1"), so the nominal models below are the run configurations as stated by the user:
S1-S6 VHS (omega = 0.67, sigma_ref = 4.5e-20 m^2 at 273 K), S0 (= 1D_5p) hard sphere, 4.5e-20 m^2.

Writes outputs/s1_s6_azimuthal/cache/collision_xsec_<run>_<source>_N<min>.npz (fit + per-temperature-bin
statistics), mirrored to analysis/. Archived run folders are only read.
"""

from __future__ import annotations

import argparse
import pickle
import time
from pathlib import Path

import numpy as np

from dsmclib import registry
from dsmclib.macro import squeeze_species
from dsmclib.paths import mirror_legacy_cache, output_dir

CAMPAIGN = "s1_s6_azimuthal"
T_REF = 273.0  # K, reference temperature of the VHS parameters
SIGMA_REF = 4.5e-20  # m^2
OMEGA_VHS = 0.67
OMEGA_HS = 0.5

# paper label -> (registry alias, nominal collision model)
RUNS = {
    "S0": ("1D_5p", "HS"),
    "S1": ("S1", "VHS"),
    "S2": ("S2", "VHS"),
    "S3": ("S3", "VHS"),
    "S4": ("S4", "VHS"),
    "S5": ("S5", "VHS"),
    "S6": ("S6", "VHS"),
}
NOMINAL_OMEGA = {"VHS": OMEGA_VHS, "HS": OMEGA_HS}

FIELDS = {"mfp": "Mean Free Path", "n": "Number Density", "T": "Kinetic Temperature", "npart": "Number Particles"}
PICKLES = {"member": "macro_grids_data.pkl", "ensemble": "combined_10runs_macro_grids_data.pkl"}

T_EDGES = np.arange(100.0, 1000.0 + 1e-9, 5.0)  # K, common temperature bins for every run
PCTS = (1, 5, 50, 95, 99)


def sigma_model(T, omega, sigma_ref=SIGMA_REF, T_ref=T_REF):
    """VHS cross section; omega = 1/2 is the hard sphere (constant sigma_ref)."""
    return sigma_ref * (T_ref / np.asarray(T, dtype=float)) ** (omega - 0.5)


def cache_path(label: str, source: str, min_particles: int) -> Path:
    return output_dir(CAMPAIGN, "cache") / f"collision_xsec_{label}_{source}_N{min_particles}.npz"


def load_fields(path: Path, source: str):
    """(mfp, n, T, npart) as (time, altitude, azimuth) float arrays, plus the file(s) they came from."""
    npy = {key: path / f"macro_{name}.npy" for key, name in FIELDS.items()}
    if source == "member" and all(p.exists() for p in npy.values()):
        out = {key: squeeze_species(np.load(p)) for key, p in npy.items()}
        files = [p.name for p in npy.values()]
    else:
        pkl = path / PICKLES[source]
        if not pkl.exists():
            raise FileNotFoundError(f"{pkl} not found (source={source})")
        print(f"  loading {pkl.name} ({pkl.stat().st_size / 1e9:.2f} GB)", flush=True)
        with pkl.open("rb") as fh:
            macro = pickle.load(fh)
        out = {key: squeeze_species(np.asarray(macro[name])) for key, name in FIELDS.items()}
        del macro
        files = [pkl.name]
    for key, arr in out.items():
        if arr.ndim == 2:  # (time, altitude) -> one azimuth column
            out[key] = arr[:, :, None]
    return out["mfp"], out["n"], out["T"], out["npart"], files


def fit_vhs(T: np.ndarray, sigma: np.ndarray):
    """OLS of ln sigma on ln(T/T_ref). Returns omega, sigma(T_ref), formal SE of omega and the log residuals."""
    x = np.log(T / T_REF)
    y = np.log(sigma)
    xm, ym = x.mean(), y.mean()
    sxx = np.sum((x - xm) ** 2)
    slope = np.sum((x - xm) * (y - ym)) / sxx
    intercept = ym - slope * xm
    resid = y - (intercept + slope * x)
    dof = max(x.size - 2, 1)
    se_slope = np.sqrt(np.sum(resid**2) / dof / sxx)
    return 0.5 - slope, np.exp(intercept), se_slope, resid


def binned(values: np.ndarray, bins: np.ndarray, nbins: int):
    """Per-bin count, mean and percentiles (PCTS) of values; bins are 0..nbins-1 for every sample."""
    count = np.bincount(bins, minlength=nbins)
    mean = np.bincount(bins, weights=values, minlength=nbins) / np.where(count > 0, count, 1)
    mean[count == 0] = np.nan
    order = np.lexsort((values, bins))
    sorted_vals = values[order]
    starts = np.concatenate([[0], np.cumsum(count)[:-1]])
    pct = np.full((len(PCTS), nbins), np.nan)
    for b in np.flatnonzero(count):
        v = sorted_vals[starts[b]:starts[b] + count[b]]
        pct[:, b] = np.percentile(v, PCTS)
    return count, mean, pct


def analyse(label: str, source: str, min_particles: int) -> dict:
    alias, model = RUNS[label]
    run = registry.run(alias)
    t0 = time.time()
    mfp, n, T, npart, files = load_fields(run.path, source)
    shape = mfp.shape
    ok = np.isfinite(mfp) & np.isfinite(n) & np.isfinite(T) & (mfp > 0) & (n > 0) & (T > 0) & (npart >= min_particles)
    n_cells = int(np.any(ok, axis=0).sum())  # distinct (altitude, azimuth) cells with at least one sample
    T_ok = T[ok]
    sigma = 1.0 / (np.sqrt(2.0) * n[ok] * mfp[ok])
    del mfp, n, T, npart

    omega, sigma_tref, se_slope, resid = fit_vhs(T_ok, sigma)
    omega_nom = NOMINAL_OMEGA[model]
    dev_nominal = sigma / sigma_model(T_ok, omega_nom) - 1.0

    nb = T_EDGES.size - 1
    inside = (T_ok >= T_EDGES[0]) & (T_ok < T_EDGES[-1])
    bins = np.digitize(T_ok[inside], T_EDGES) - 1
    count, sig_mean, sig_pct = binned(sigma[inside], bins, nb)
    _, dev_mean, dev_pct = binned(dev_nominal[inside], bins, nb)
    T_mean = np.bincount(bins, weights=T_ok[inside], minlength=nb) / np.where(count > 0, count, 1)
    T_mean[count == 0] = np.nan

    out = dict(
        label=label, alias=alias, run=run.path.name, source=source, files=np.array(files),
        nominal_model=model, nominal_omega=omega_nom, sigma_ref_nominal=SIGMA_REF, T_ref=T_REF,
        min_particles=min_particles, shape=np.array(shape),
        n_samples=int(T_ok.size), n_samples_total=int(np.prod(shape)), n_cells=n_cells,
        n_cells_total=int(shape[1] * shape[2]), n_outside_bins=int((~inside).sum()),
        omega=omega, omega_se_formal=se_slope, sigma_tref=sigma_tref,
        rms_log_resid=float(np.sqrt(np.mean(resid**2))), max_abs_log_resid=float(np.abs(resid).max()),
        rms_dev_nominal=float(np.sqrt(np.mean(dev_nominal**2))), max_abs_dev_nominal=float(np.abs(dev_nominal).max()),
        T_min=float(T_ok.min()), T_max=float(T_ok.max()),
        T_p01=float(np.percentile(T_ok, 1)), T_p99=float(np.percentile(T_ok, 99)),
        sigma_min=float(sigma.min()), sigma_max=float(sigma.max()),
        T_edges=T_EDGES, pcts=np.array(PCTS), bin_count=count, bin_T_mean=T_mean,
        bin_sigma_mean=sig_mean, bin_sigma_pct=sig_pct, bin_dev_mean=dev_mean, bin_dev_pct=dev_pct,
    )
    print(f"  {label} ({alias}, {run.path.name}): {out['n_samples']:,} samples in {n_cells:,} cells, "
          f"T {out['T_min']:.0f}-{out['T_max']:.0f} K; omega = {omega:.5f}, sigma({T_REF:.0f} K) = {sigma_tref:.5e} m^2, "
          f"rms ln-resid {out['rms_log_resid']:.1e}; vs {model}: rms {out['rms_dev_nominal']:.1e} "
          f"[{time.time() - t0:.0f} s]", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=list(RUNS), choices=list(RUNS))
    ap.add_argument("--source", choices=list(PICKLES), default="member",
                    help="member: single-run fields (default); ensemble: S1-S3 10-member mean pickle")
    ap.add_argument("--min-particles", type=int, default=50)
    ap.add_argument("--rebuild", action="store_true", help="recompute runs whose cache already exists")
    args = ap.parse_args()

    for label in args.runs:
        path = cache_path(label, args.source, args.min_particles)
        if path.exists() and not args.rebuild:
            print(f"  {label}: cached ({path.name})")
            continue
        out = analyse(label, args.source, args.min_particles)
        np.savez(path, **out)
        mirror_legacy_cache(path)
        print(f"  saved {path}")


if __name__ == "__main__":
    main()
