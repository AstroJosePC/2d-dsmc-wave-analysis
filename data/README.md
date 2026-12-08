# Input archives

Production and independent archival inputs are deliberately separate.

The production archive is **2d-dsmc-wave-data.zip**, 3,628,585,245 bytes,
SHA-256 `df12c1480031d013be111af27a0755c1dba4cfcec650056835e0b49f8ab7b087`.
The paired revised data version is **2.0.0**,
https://doi.org/10.5281/zenodo.24961910. Download `2d-dsmc-wave-data.zip`,
`analysis-evidence-inputs.zip`, and `verified-revision-results.zip` from that record.
Direct production-archive download:
https://zenodo.org/records/24961910/files/2d-dsmc-wave-data.zip?download=1

The preserved older data version is https://doi.org/10.5281/zenodo.18667492;
the data-family concept DOI is https://doi.org/10.5281/zenodo.18667491.
The older version is insufficient for revised production reproduction. It remains
the historical source for the separately labeled independent archival workflow.

```text
python workflows/prepare_data.py --archive 2d-dsmc-wave-data.zip --output C:/short/production --sha256 df12c1480031d013be111af27a0755c1dba4cfcec650056835e0b49f8ab7b087
```

The extracted root contains P26 and S1_128_azi through S6_1024_azi. Each holds
density_data.npy, temperature_data.npy, time_stamps.npy, forced_columns.txt,
Info/ and PROVENANCE.txt; S6 also contains preforcing_fields.npz. The archive’s
SHA256SUMS.txt identifies its individual files. Its original contents are unchanged.
S1–S3 are ten-member mean fields. S4 is the 2024 two-cell production run.

The **analysis-evidence-inputs.zip** companion contains:

- uncertainty/data and uncertainty_imposed/data: supplied S6 QA fields;
- uncertainty/saved_outputs: original saved QA arrays, distinct from fresh runs;
- collision/data: member subsamples, subsampling manifest and full-fit caches;
- independent_inputs: original public reduced S6 fields and original run metadata;
- independent_expected: complete retained independent JSON and 15 numeric arrays.

Extract this companion into C:/short/evidence. Its SHA-256 is in the paired
Zenodo file manifest and `provenance/evidence_input_manifest.json` identifies
every extracted file. Do not replace production P26/S4 with older derived curves
or the experimental thick-band archive. To rebuild independent reduced fields
from the original public archive instead, use:

```text
python revision/prepare_inputs.py --download-original-s6 --output C:/short/original_independent
```

That downloader verifies the pinned original S6 archive. Its scope is the
independent workflow, not current production reconstruction. The companion
metadata includes inherited original S4 and therefore is not the production ledger.
