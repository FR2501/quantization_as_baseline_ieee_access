# Quantization as a baseline

*** AI Disclaimer: This is a streamlined version of the original code at [https://github.com/FR2501/quantization_as_baseline](https://github.com/FR2501/quantization_as_baseline). The streamlining was performed using Claude Opus 5.5, all resulting files were manually verified and experiments repeated. ***

Code and results for the paper
 
> F. Richter and B. Schäfer, "The undervalued role of quantization as a baseline in lossy compression of univariate floating-point time series", IEEE Access.
 
Every figure generated from data (Figs. 2–16) and every number quoted in the text can be rebuilt from the CSV files in `results/`, without the datasets and in about a minute. To re-measure, run the experiments; they write those CSVs again.
 
## Setup
 
Python 3.12 or newer.
 
```bash
pip install -r requirements.txt
make -C third_party/libbsc        # builds BSC 3.1.0, the version used in the paper
```
 
gzip and zstd must be on `PATH`. Two experiments need extra programs:
 
| Experiment | Needs |
|---|---|
| SZ3 comparison (Fig. 12) | the `sz3` command line tool from [SZ3](https://github.com/szcompressor/SZ3), release 3.4 (tag `v3.4.0`); set `QB_SZ3` if it is not on `PATH` |
| Runtime and memory (Figs. 15, 16) | GNU time at `/usr/bin/time` (`QB_GNU_TIME` otherwise) |
 
## Only rebuilding the figures and numbers
 
```bash
python make_figures.py      # -> figures/fig02_... to fig16_...
python paper_numbers.py     # every number in the text, paper vs. current results
```
 
Fig. 7 additionally needs the normalized UCR-TSCA datasets (see below).
 
## Re-running the experiments
 
### Data
 
```
datasets/raw/ucr_tsca/<Name>/<Name>_TRAIN.tsv, <Name>_TEST.tsv   (128 datasets)
datasets/raw/lfzip/<name>.npy                                    (6 datasets)
```
 
- UCR Time Series Classification Archive 2018: https://www.cs.ucr.edu/~eamonn/time_series_data_2018/ (the `UCRArchive_2018` folder, one subfolder per dataset).
- LFZip evaluation datasets: https://github.com/shubhamchandak94/LFZip/tree/master/data/evaluation_datasets (`acc`, `dna`, `gas`, `gyr`, `pow`, `ppg` as float32 `.npy`).
 
The synthetic datasets are generated on the first run. Datasets containing NaN or infinite values after normalization are skipped and reported.
 
### Running
 
```bash
./run_all.sh
```
 
or one experiment at a time (each writes one CSV to `results/`):
 
| Command | Paper | Output |
|---|---|---|
| `python -m experiments.run_main` | Figs. 2–6, 11; Sections V-B to V-F | `results/main.csv` |
| `python -m experiments.run_rd` | Figs. 8, 9 | `results/rd.csv` |
| `python -m experiments.run_lfzip_table` | Table 1 | `results/lfzip_table.csv` |
| `python -m experiments.run_sz3` | Fig. 12 | `results/sz3.csv` |
| `python -m experiments.run_zfp` | Section V-G (ZFP) | `results/zfp.csv` |
| `python -m experiments.run_concat_vs_reset` | Appendix A, Figs. 13, 14 | `results/concat_vs_reset.csv` |
| `python -m experiments.run_resources` | Appendix B, Figs. 15, 16 | `results/resources_*.csv` |
 
Fig. 1 (the PQE diagram) and Fig. 10 (synthetic examples, generated dirFig. 11 in the paper was produced with an earlier version of the NLMS predictor that used the reconstructed values up to t−2 instead of t−1 as its input window. This repository contains the corrected predictor (Section IV-B of the paper), with which `make_figures.py` produces an updated Fig. 11. The results agree at δ = 10⁻⁵ and 10⁻³; at δ = 10⁻¹, the corrected NLMS compresses somewhat worse on the AR and step-function datasets, so direct quantization compares slightly more favourably than in the published figure. All other figures and numbers in the paper were produced with the corrected predictor.
 
The SZ3 results in `results/sz3.csv` (Fig. 12) were measured with SZ3 3.4 (compressed data format version 3.4.0, as recorded in the header of every `.sz` file). Use that release: an older SZ3 (before 3.3.2) that we tried compresses these one-dimensional series considerably worse, so that direct quantization + BSC is ahead on 91% / 84% / 99% of the datasets instead of 31% / 36% / 92%.
 
stead of 31% / 36% / 92%).
 
The runtime and memory results in `results/resources_*.csv` (Figs. 15, 16) were measured with an earlier version of this code in which direct quantization was a Python loop over all values. In this repository it is vectorized (same output), so re-running the benchmark gives considerably faster times for direct quantization. The entropy coder measurements (Fig. 16) and the Lorenzo and NLMS stages are not affected.
 
**Runtime.** The predictors are written in Python with one loop iteration per value, so the full run takes many hours (mostly NLMS and Lorenzo on the larger UCR-TSCA datasets, and the Python Huffman coder). Experiments run in parallel on all cores (`QB_WORKERS` to change). `python -m experiments.run_main --bsc-only` skips Huffman, gzip and zstd and is enough for everything except Fig. 2 and the entropy-coder comparison in Section V-B. Run the resource benchmark last and alone, since parallel load distorts its timings.
 
**Caching.** Intermediate files (deltas, compressed files, reconstructions) go to `cache/` and are reused, so an interrupted run continues where it stopped. Files are written under temporary names and renamed when complete. Delete `cache/` to start over; it can grow to tens of GB.
 
### Configuration
 
All paths and programs are in `config.py`; each can be overridden with an environment variable (`QB_DATASETS_ROOT`, `QB_CACHE_ROOT`, `QB_RESULTS_DIR`, `QB_FIGURES_DIR`, `QB_BSC`, `QB_SZ3`, `QB_GNU_TIME`, `QB_WORKERS`).
 
## Software versions
 
The results in `results/` were produced with Python 3.14.10, padasip 1.2.2, BSC 3.1.0 (`-b64p -e2`, the settings LFZip uses: 64 MB blocks, preprocessing disabled, adaptive QLFC), gzip 1.15 and zstd 1.5.7 (default levels), SZ3 3.4 and zfpy 1.0.1. `python tool_versions.py` prints the versions installed on your system.
 
## Layout
 
```
config.py                 paths, external programs, parallelism
qbaseline/                quantizer, predictors (Zero, Lorenzo, NLMS), entropy coders,
                          ZFP wrapper, compressibility statistics, data preparation,
                          synthetic data, experiment runner
experiments/              one script per experiment, each writing one CSV to results/
make_figures.py           results/*.csv -> figures/
paper_numbers.py          results/*.csv -> numbers in the text
tool_versions.py          versions of all external programs and Python packages
third_party/libbsc/       BSC 3.1.0 source (Apache License 2.0, Ilya Grebnov)
```
 
## Contact
 
Fabian Richter, fabian.richter@kit.edu
 
