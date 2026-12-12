# TALIS 2024 digital teaching replication

This repository accompanies *School context and professional resources for digital teaching: A comparative TALIS 2024 analysis*. It reproduces the paper’s statistical results, tables and figures from the OECD public-use lower-secondary teacher and principal files.

The analysis covers 49 education systems, 99,545 teachers and 10,142 schools. It accounts for the survey design using 100 Fay replicate weights. It reports pooled and within-school models, checks sensitivity to retention weighting and sparse shortage groups, and examines variation across systems with random-effects meta-regression.

## Reproduce the analysis

Use Python 3.14. In a terminal opened at the repository root, run:

```shell
python -m pip install -r requirements.txt
python reproduce.py
```

The first run downloads about 165 MB from OECD. The downloader verifies file size, SHA-256 and the expected archive members. The archive names, URLs and checksums are in [the frozen source manifest](reference/download_manifest.json). See the [OECD TALIS 2024 database](https://www.oecd.org/en/data/datasets/talis-2024-database.html) for the source data and access terms.

If you already have both archives, pass their containing directory. This verifies and reads the archives in place.

```shell
python reproduce.py --offline --data-dir "PATH_TO_OECD_ARCHIVES"
```

The full run can take several minutes. No LaTeX installation is needed to run the analysis. The scripts write the detailed and concise TeX tables, three result figures and a conceptual framework as vector PDFs to `outputs/assets/`.

| Path | Contents |
| --- | --- |
| `scripts/prepare_data.py` | OECD archive download and verification |
| `scripts/analyse_international.py` | Survey estimates, regression models and sensitivity analyses |
| `scripts/diagnose_selection.py` | Retained and excluded sample profiles |
| `scripts/render_international.py` | Table and figure generation plus aggregate coefficient exports |
| `scripts/validate_international.py` | Sample checks and independent Viet Nam regression cross-checks and comparisons against the frozen benchmarks |
| `reference/` | Frozen provenance and selected aggregate benchmarks |
| `outputs/` | Generated full estimates, diagnostics and exhibits |

Raw archives, generated files and local environments are excluded from Git. The repository contains public-use download references and aggregate results. The LaTeX submission package includes a separate anonymous replication archive for double-anonymous review.

## Publish a Git copy

Select a remote repository and replace `YOUR_REMOTE_URL` with its actual URL. From this folder:

```shell
git status --short
git add .
git diff --cached --stat
git commit -m "Add TALIS 2024 replication code"
git remote add origin YOUR_REMOTE_URL
git push -u origin main
```

The choice of remote, repository visibility and any release license belongs to the project authors.
