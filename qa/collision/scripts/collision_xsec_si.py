#!/usr/bin/env python3
"""SI table and figure: collision cross section vs temperature per run, from the compute_collision_xsec caches.

    python campaigns/s1_s6_azimuthal/collision_xsec_si.py                     # table (CSV + LaTeX) + figure
    python campaigns/s1_s6_azimuthal/collision_xsec_si.py --copy-to ~/Documents

Reads outputs/s1_s6_azimuthal/cache/collision_xsec_<run>_<source>_N<min>.npz. Writes
tables/table_si_collision_xsec_<source>_N<min>.{csv,tex} and figures/figure_si_collision_xsec_<source>_N<min>.{pdf,png}.
Existing files are never replaced: a taken name gets the next free _v2, _v3, ... suffix (the same for --copy-to).

Design: the repo's Graphite Telemetry system (dsmclib.graphite; docs/reports/ubc_hold_carberry/design_philosophy.md),
adapted to a full-colour plate that survives black-and-white printing. Measurement is marks, theory is lines:
the two reference laws are thin lines (VHS charcoal solid, hard sphere grey dashed) and the runs are markers
only. Each run is identified redundantly by marker shape, a lightness-ordered ink (viridis, dark S1 to light
S6, so the order of azimuthal resolution survives in greyscale) and, in panel b, a dash pattern. The 1-D
hard-sphere run S0 is charcoal crosses. Runs that coincide on a law would hide each other, so each run's
markers sit on every 7th temperature bin, offset by run; every plotted marker is that run's own bin mean.
Panel b magnifies the departure from each run's nominal law by 10^4. Numbers come from the caches, never typed.

Viscosity ratio (panel c, table column mu_ratio_*). MarsAtmos (Source/MOD_Collisions.f90, unchanged since the
2023 initial commit) defines the VHS cross section against the relative speed of each pair,
    sigma(c_r) = ref_xsec (cbar_r,ref / c_r)^(2 omega - 1),  cbar_r,ref = sqrt(8 k 273 / (pi m_r)),
i.e. ref_xsec is the cross section at the MEAN relative speed of a 273 K gas, with no Gamma(5/2 - omega)
normalisation (Bird 1994 defines d_ref so that the Gamma factor appears); thermal scattering is isotropic,
hard sphere is sigma = ref_xsec, and O uses ref_xsec = 4.5e-20 m^2, omega = 0.67 (MOD_Species.f90 Thermal_O).
The output mean free path is cbar / (n sigma(cbar_r(T)) cbar_r), so the recovered per-cell
sigma_lambda(T) = sigma(cbar_r(T)). Chapman-Enskog first approximation, isotropic scattering:
    mu_VHS / mu_HS = 6 (pi/4)^nu sigma_HS / (Gamma(4 - nu) sigma_lambda(T)),  nu = omega - 1/2,
which is 24/((5-2w)(7-2w)) (T/T_ref)^nu only under Bird's normalisation. Evaluated per cell with the cell's
recovered sigma and the run's fitted omega; sigma_HS = 4.5e-20 m^2 (S0 and the 2025 1-D runs). S0 gives 1 by
construction. This is the transport coefficient of the collision model, not a viscosity measured from shear.
"""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.special import gamma

from dsmclib import graphite as G
from dsmclib.paths import output_dir
from compute_collision_xsec import CAMPAIGN, OMEGA_VHS, RUNS, SIGMA_REF, T_REF, cache_path, sigma_model

MARKERS = {"S0": "X", "S1": "o", "S2": "s", "S3": "^", "S4": "D", "S5": "v", "S6": "P"}
DASHES = {"S0": (None, None), "S1": (0, (1, 0)), "S2": (0, (5, 1.6)), "S3": (0, (1.2, 1.2)),
          "S4": (0, (5, 1.4, 1.2, 1.4)), "S5": (0, (2.6, 1.4)), "S6": (0, (7, 1.4, 1.2, 1.4, 1.2, 1.4))}
MIN_BIN_COUNT = 50  # bins with fewer accepted samples are not drawn (scaled up for large runs, see good_bins)
MIN_BIN_FRACTION = 1e-5


def good_bins(d):
    return d["bin_count"] >= max(MIN_BIN_COUNT, MIN_BIN_FRACTION * int(d["n_samples"]))
STAGGER = 7
DEV_SCALE = 1e4
T_BACKGROUND = 270.0  # K, isothermal background of the S-runs (dsmclib.heating T0)
SIGMA_HS = 4.5e-20  # m^2, hard-sphere cross section of S0 and the 2025 1-D runs


def mu_ratio(sigma_lambda, omega, sigma_hs=SIGMA_HS):
    """mu(model) / mu_HS(sigma_hs), Chapman-Enskog first approximation, isotropic scattering, MarsAtmos sigma_ref.

    sigma_lambda: the cross section at the mean relative speed of temperature T (what 1/(sqrt2 n lambda) returns).
    """
    nu = omega - 0.5
    return 6.0 * (np.pi / 4.0) ** nu * sigma_hs / (gamma(4.0 - nu) * np.asarray(sigma_lambda, dtype=float))


def mu_ratio_bird(T, omega, sigma_ref=SIGMA_REF, sigma_hs=SIGMA_HS, T_ref=T_REF):
    """The same ratio if sigma_ref had Bird's (1994) normalisation: 24/((5-2w)(7-2w)) (T/T_ref)^(w-1/2)."""
    return 24.0 / ((5 - 2 * omega) * (7 - 2 * omega)) * (sigma_hs / sigma_ref) * (np.asarray(T, float) / T_ref) ** (omega - 0.5)


def run_colors(labels):
    cmap = plt.get_cmap("viridis")
    s_runs = [l for l in labels if l != "S0"]
    col = {l: cmap(0.04 + 0.78 * i / max(len(s_runs) - 1, 1)) for i, l in enumerate(s_runs)}
    col["S0"] = G.CHARCOAL
    return col


def fresh(path: Path, siblings=()) -> Path:
    """path, or path with the first _vN suffix for which it and its sibling suffixes are all unused."""
    def taken(p):
        return p.exists() or any(p.with_suffix(s).exists() for s in siblings)
    if not taken(path):
        return path
    k = 2
    while taken(path.with_name(f"{path.stem}_v{k}{path.suffix}")):
        k += 1
    return path.with_name(f"{path.stem}_v{k}{path.suffix}")


def load(labels, source, min_particles):
    out = {}
    for label in labels:
        with np.load(cache_path(label, source, min_particles)) as f:
            out[label] = {k: f[k] for k in f.files}
    return out


def grid_label(d) -> str:
    n_azi = int(d["shape"][2])
    return "1-D" if n_azi == 1 else f"{n_azi} azimuthal cells"


def cell_mean_mu_ratio(d) -> float:
    """Sample-weighted mean of the per-cell ratio, from the per-bin mean cross sections (within-bin spread ~1e-4)."""
    good = d["bin_count"] > 0
    r = mu_ratio(d["bin_sigma_mean"][good], float(d["omega"]))
    return float(np.sum(r * d["bin_count"][good]) / np.sum(d["bin_count"][good]))


def table_rows(data):
    rows = []
    for label, d in data.items():
        rows.append({
            "run": label,
            "alias": str(d["alias"]),
            "results_folder": str(d["run"]),
            "source_files": ";".join(str(x) for x in d["files"]),
            "grid": grid_label(d),
            "nominal_model": str(d["nominal_model"]),
            "nominal_omega": float(d["nominal_omega"]),
            "omega_fit": float(d["omega"]),
            "omega_se_formal": float(d["omega_se_formal"]),
            "sigma_273K_fit_m2": float(d["sigma_tref"]),
            "sigma_273K_nominal_m2": float(SIGMA_REF),
            "T_min_K": float(d["T_min"]),
            "T_max_K": float(d["T_max"]),
            "T_p01_K": float(d["T_p01"]),
            "T_p99_K": float(d["T_p99"]),
            "rms_ln_residual_fit": float(d["rms_log_resid"]),
            "max_abs_ln_residual_fit": float(d["max_abs_log_resid"]),
            "rms_rel_dev_nominal": float(d["rms_dev_nominal"]),
            "max_abs_rel_dev_nominal": float(d["max_abs_dev_nominal"]),
            "n_cells_used": int(d["n_cells"]),
            "n_cells_total": int(d["n_cells_total"]),
            "n_cell_samples_used": int(d["n_samples"]),
            "n_cell_samples_total": int(d["n_samples_total"]),
            "min_particles": int(d["min_particles"]),
            "mu_ratio_vs_HS_270K": float(mu_ratio(sigma_model(T_BACKGROUND, float(d["omega"])) * float(d["sigma_tref"]) / SIGMA_REF,
                                                  float(d["omega"]))),
            "mu_ratio_vs_HS_at_T_min": float(mu_ratio(sigma_model(d["T_min"], float(d["omega"])) * float(d["sigma_tref"]) / SIGMA_REF,
                                                      float(d["omega"]))),
            "mu_ratio_vs_HS_at_T_max": float(mu_ratio(sigma_model(d["T_max"], float(d["omega"])) * float(d["sigma_tref"]) / SIGMA_REF,
                                                      float(d["omega"]))),
            "mu_ratio_vs_HS_cell_mean": cell_mean_mu_ratio(d),
            "mu_ratio_vs_HS_270K_bird_convention": float(mu_ratio_bird(T_BACKGROUND, float(d["nominal_omega"]))),
        })
    return rows


def sci_tex(x: float, digits: int = 1) -> str:
    m, e = f"{x:.{digits}e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


def write_tex(rows, path: Path, min_particles: int):
    lines = [
        "% generated by refactored/campaigns/s1_s6_azimuthal/collision_xsec_si.py; do not edit by hand",
        "\\begin{table}[ht]",
        "\\centering",
        "\\caption{Collision cross section recovered from the per-cell solver output, "
        "$\\sigma = 1/(\\sqrt{2}\\,n\\,\\lambda)$, fitted with "
        f"$\\sigma(T) = \\sigma(T_\\mathrm{{ref}})\\,(T_\\mathrm{{ref}}/T)^{{\\omega-1/2}}$, $T_\\mathrm{{ref}} = {T_REF:.0f}$~K. "
        f"Cells with at least {min_particles} computational particles; $N_\\mathrm{{cells}}$ counts spatial cells, "
        "$N_\\mathrm{samples}$ cell outputs (time $\\times$ cells). The residual is the rms of "
        "$\\ln\\sigma$ about the fit. $\\mu/\\mu_\\mathrm{HS}$: first Chapman--Enskog viscosity of the run's "
        "collision model relative to hard spheres with $\\sigma = 4.5\\times10^{-20}$ m$^2$, isotropic scattering, "
        "$\\sigma_\\mathrm{ref}$ defined at the mean relative speed at 273 K as in the solver.}",
        "\\label{tab:collision_xsec}",
        "\\small",
        "\\begin{tabular}{llrrrrrrr}",
        "\\toprule",
        "Run & Model & $\\omega$ & $\\sigma(273\\,\\mathrm{K})$ [$10^{-20}$ m$^2$] & $T$ range [K] & "
        "Residual & $N_\\mathrm{cells}$ & $N_\\mathrm{samples}$ & $\\mu/\\mu_\\mathrm{HS}$ (270 K) \\\\",
        "\\midrule",
    ]
    for r in rows:
        lines.append(
            f"{r['run']} & {r['nominal_model']} & {r['omega_fit']:.4f} & {r['sigma_273K_fit_m2'] / 1e-20:.4f} & "
            f"{r['T_min_K']:.0f}--{r['T_max_K']:.0f} & {sci_tex(r['rms_ln_residual_fit'])} & "
            f"{r['n_cells_used']:,} & {r['n_cell_samples_used']:,} & {r['mu_ratio_vs_HS_270K']:.3f} \\\\".replace(",", "{,}")
        )
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    path.write_text("\n".join(lines))


def make_figure(data, labels, min_particles):
    G.setup()
    col = run_colors(labels)
    fig = plt.figure(figsize=(G.WIDTH, 7.4))
    gs = fig.add_gridspec(3, 1, height_ratios=[3, 2, 2.6], hspace=0.28, left=0.1, right=0.98, top=0.865, bottom=0.07)
    ax_a = fig.add_subplot(gs[0])
    ax_b = fig.add_subplot(gs[1], sharex=ax_a)
    ax_c = fig.add_subplot(gs[2], sharex=ax_a)

    # temperature span of the drawn bins over all runs
    lo, hi = np.inf, -np.inf
    for d in data.values():
        good = good_bins(d)
        edges = d["T_edges"]
        lo, hi = min(lo, edges[:-1][good].min()), max(hi, edges[1:][good].max())
    T_line = np.linspace(lo, hi, 400)

    # references: thin lines, drawn under the markers
    ax_a.plot(T_line, sigma_model(T_line, OMEGA_VHS) / 1e-20, color=G.CHARCOAL, lw=0.9, zorder=2)
    ax_a.plot(T_line, sigma_model(T_line, 0.5) / 1e-20, color=G.GREY, lw=0.9, ls=(0, (5, 2.5)), zorder=2)
    ax_b.axhline(0.0, color=G.LIGHT, lw=0.6, zorder=1)

    for i, label in enumerate(labels):
        d = data[label]
        good = good_bins(d)
        T = d["bin_T_mean"]
        sig = d["bin_sigma_mean"] / 1e-20
        dev = d["bin_dev_mean"] * DEV_SCALE
        idx = np.flatnonzero(good)
        pick = idx[(idx % STAGGER) == (i % STAGGER)]
        mk = dict(marker=MARKERS[label], ms=4.4 if label != "S0" else 4.8, mfc=col[label], mec=G.CHARCOAL if label != "S0" else col[label],
                  mew=0.4 if label != "S0" else 0.0, ls="none", zorder=4)
        ax_a.plot(T[pick], sig[pick], **mk)
        # panel b: the bin-mean departure as a line (dash per run) with the same staggered markers
        if label != "S0":
            ax_b.plot(T[good], dev[good], color=col[label], lw=1.0, ls=DASHES[label], zorder=3)
        ax_b.plot(T[pick], dev[pick], **mk)
        # panel c: per-cell viscosity ratio from the recovered cross section (bin means)
        ax_c.plot(T[pick], mu_ratio(d["bin_sigma_mean"][pick], float(d["omega"])), **mk)

    ax_a.set_ylabel(r"$\sigma$  [10$^{-20}$ m$^2$]")
    ax_b.set_ylabel(r"$(\sigma/\sigma_\mathrm{nominal} - 1)\times10^{4}$")
    ax_c.set_xlabel(r"kinetic temperature $T$  [K]")
    ax_c.set_ylabel(r"$\mu\,/\,\mu_\mathrm{HS}$")
    ax_a.set_xlim(lo - 5, hi + 5)
    plt.setp(ax_a.get_xticklabels(), visible=False)
    plt.setp(ax_b.get_xticklabels(), visible=False)
    G.tick_mono(ax_a, ax_b, ax_c)

    # panel c references: Chapman-Enskog with the solver's sigma_ref, the Bird-normalised estimate, hard sphere
    ax_c.plot(T_line, mu_ratio(sigma_model(T_line, OMEGA_VHS), OMEGA_VHS), color=G.CHARCOAL, lw=0.9, zorder=2)
    ax_c.plot(T_line, mu_ratio_bird(T_line, OMEGA_VHS), color=G.GREY, lw=0.9, ls=(0, (1.2, 1.6)), zorder=2)
    ax_c.axhline(1.0, color=G.GREY, lw=0.9, ls=(0, (5, 2.5)), zorder=2)
    r0 = float(mu_ratio(sigma_model(T_BACKGROUND, OMEGA_VHS), OMEGA_VHS))
    rb = float(mu_ratio_bird(T_BACKGROUND, OMEGA_VHS))
    ax_c.axvline(T_BACKGROUND, color=G.LIGHT, lw=0.6, zorder=1)
    ax_c.annotate(f"{T_BACKGROUND:.0f} K: {r0:.3f}", (T_BACKGROUND, r0), xytext=(10, -34), textcoords="offset points",
                  fontproperties=G.mono(6.6), color=G.CHARCOAL,
                  arrowprops=dict(arrowstyle="-", color=G.GREY, lw=0.5, shrinkA=1, shrinkB=2))
    ax_c.legend(handles=[
        Line2D([], [], color=G.CHARCOAL, lw=0.9, label=r"VHS $\omega$ = 0.67, solver $\sigma_\mathrm{ref}$ at mean $c_r$(273 K)"),
        Line2D([], [], color=G.GREY, lw=0.9, ls=(0, (1.2, 1.6)),
               label=rf"same, Bird-normalised $\sigma_\mathrm{{ref}}$: 24/[(5$-$2$\omega$)(7$-$2$\omega$)] = {rb:.3f} at {T_BACKGROUND:.0f} K"),
        Line2D([], [], color=G.GREY, lw=0.9, ls=(0, (5, 2.5)), label="hard sphere (S0)"),
    ], loc="upper left", fontsize=6.8, handlelength=2.6, borderaxespad=0.4)
    ax_c.set_title(r"c   Chapman–Enskog viscosity relative to the hard sphere, $\sigma_\mathrm{HS}$ = 4.5$\times$10$^{-20}$ m$^2$, per cell", pad=4)
    ax_a.set_title("a   cross section recovered from the solver's mean free path", pad=4)
    ax_b.set_title("b   departure from the nominal law (VHS for S1–S6, hard sphere for S0)", pad=4)

    ax_a.legend(handles=[
        Line2D([], [], color=G.CHARCOAL, lw=0.9,
               label=rf"VHS  $\omega$ = {OMEGA_VHS:.2f},  $\sigma_\mathrm{{ref}}$ = {SIGMA_REF / 1e-20:.1f}$\times$10$^{{-20}}$ m$^2$ at {T_REF:.0f} K"),
        Line2D([], [], color=G.GREY, lw=0.9, ls=(0, (5, 2.5)),
               label=rf"hard sphere  $\sigma$ = {SIGMA_REF / 1e-20:.1f}$\times$10$^{{-20}}$ m$^2$"),
    ], loc="lower left", fontsize=6.8, handlelength=2.6, borderaxespad=0.4)

    # header line and run key above panel a
    fig.text(0.1, 0.965, rf"O, single species  ·  $\sigma = 1/(\sqrt{{2}}\,n\,\lambda)$ per output cell  ·  "
             rf"cells with $\geq${min_particles} computational particles  ·  markers: {5:.0f} K bin means",
             fontsize=7.4, color=G.GRAPHITE, va="top")
    handles = []
    for label in labels:
        d = data[label]
        h = Line2D([], [], color=col[label] if label != "S0" else G.CHARCOAL, lw=1.0 if label != "S0" else 0,
                   ls=DASHES[label] if label != "S0" else "none", marker=MARKERS[label],
                   ms=4.4, mfc=col[label], mec=G.CHARCOAL if label != "S0" else col[label], mew=0.4 if label != "S0" else 0)
        handles.append((h, f"{label}  {grid_label(d).replace(' azimuthal cells', ' azi').replace('1-D', '1-D hard sphere')}"))
    ncol = 4  # matplotlib fills legend columns first; reorder so the key reads row by row
    nrow = -(-len(handles) // ncol)
    order = [r * ncol + c for c in range(ncol) for r in range(nrow) if r * ncol + c < len(handles)]
    handles = [handles[k] for k in order]
    fig.legend([h for h, _ in handles], [t for _, t in handles], loc="upper left", bbox_to_anchor=(0.1, 0.945),
               ncol=ncol, fontsize=6.8, handlelength=2.6, columnspacing=1.2, handletextpad=0.5, labelspacing=0.5,
               frameon=False, prop=G.mono(6.6))
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=list(RUNS), choices=list(RUNS))
    ap.add_argument("--source", default="member")
    ap.add_argument("--min-particles", type=int, default=50)
    ap.add_argument("--copy-to", type=Path, default=None, help="also copy the figure (PNG + PDF) to this folder")
    args = ap.parse_args()

    data = load(args.runs, args.source, args.min_particles)
    tag = f"{args.source}_N{args.min_particles}"
    rows = table_rows(data)

    tables = output_dir(CAMPAIGN, "tables")
    csv_path = fresh(tables / f"table_si_collision_xsec_{tag}.csv", siblings=(".tex",))
    with csv_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tex_path = csv_path.with_suffix(".tex")
    write_tex(rows, tex_path, args.min_particles)
    print(f"Saved {csv_path}\nSaved {tex_path}")

    print(f"{'run':4} {'model':5} {'omega':>8} {'sigma(273K)':>12} {'T range K':>11} {'rms ln-res':>10} "
          f"{'max|dev|':>9} {'cells':>7} {'samples':>12}")
    for r in rows:
        print(f"{r['run']:4} {r['nominal_model']:5} {r['omega_fit']:8.5f} {r['sigma_273K_fit_m2']:12.5e} "
              f"{r['T_min_K']:5.0f}-{r['T_max_K']:<5.0f} {r['rms_ln_residual_fit']:10.1e} "
              f"{r['max_abs_rel_dev_nominal']:9.1e} {r['n_cells_used']:7d} {r["n_cell_samples_used"]:12,d} mu/muHS(270K) {r["mu_ratio_vs_HS_270K"]:.4f} [{r["mu_ratio_vs_HS_at_T_min"]:.3f}-{r["mu_ratio_vs_HS_at_T_max"]:.3f}] cellmean {r["mu_ratio_vs_HS_cell_mean"]:.4f}")

    fig = make_figure(data, args.runs, args.min_particles)
    figures = output_dir(CAMPAIGN, "figures")
    pdf = fresh(figures / f"figure_si_collision_xsec_{tag}.pdf", siblings=(".png",))
    png = pdf.with_suffix(".png")
    fig.savefig(pdf)
    fig.savefig(png, dpi=300)
    print(f"Saved {pdf}\nSaved {png}")

    if args.copy_to is not None:
        dest_dir = args.copy_to.expanduser()
        dest_pdf = fresh(dest_dir / pdf.name, siblings=(".png",))
        shutil.copy2(pdf, dest_pdf)
        shutil.copy2(png, dest_pdf.with_suffix(".png"))
        print(f"Copied to {dest_pdf} and {dest_pdf.with_suffix('.png')}")


if __name__ == "__main__":
    main()
