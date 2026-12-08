Download `2d-dsmc-wave-data.zip`, version 2.0.0 or later, from Zenodo:
[10.5281/zenodo.18667491](https://doi.org/10.5281/zenodo.18667491) (all versions). Version 1.0.0 lacks files
the scripts need. From the repository root:

```bash
unzip 2d-dsmc-wave-data.zip -d data
```

This gives the layout below. To keep the data elsewhere, unzip it there and point `DSMC_DATA_PATH` at it:

```
data/
  P26/  S1_128_azi/  S2_256_azi/  S3_384_azi/  S4_512_azi/  S5_640_azi/  S6_1024_azi/
  2d_growth_peak_data.parquet       per-column growth peaks of 2024, behind SI Figure S2
  2d_spherical_growth_profiles.pkl  P26 growth profile (SI Figure S2)
```

Each run folder holds:

| File | Contents |
|---|---|
| `density_data.npy`, `temperature_data.npy` | float64 fields shaped (time, radial cell, azimuthal cell) |
| `time_stamps.npy` | output times [s] as written by the solver |
| `forced_columns.txt` | the azimuthal cells under the forcing footprint (0-based) |
| `Info/` | the solver's grid and parameter files |
| `preforcing_fields.npz` (S6 only) | solver mean free path, thermal speed, scale height, Knudsen number, temperature and particle count over the 17 pre-forcing outputs (Table 3, Figure 4b) |

P26 is the 1D radial reference (80 radial cells). S1–S3 are each the mean of 10 independent members. S4 is the
2024 run.
