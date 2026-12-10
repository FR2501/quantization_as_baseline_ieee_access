"""
SZ3 vs. direct quantization + BSC on UCR-TSCA (Section V-G; Fig. 12).

For every dataset and error bound:
  - SZ3 with its default configuration and an absolute error bound, on the normalized data
    written as a raw little-endian float32 file,
  - SZ3 with ALGO_NOPRED (same quantizer and Huffman + zstd back end, no prediction).
    QuantizationBinTotal is set per dataset and bound so that no value falls outside the
    quantization range (SZ3 would store those as raw floats). Not in the paper, but it
    separates the effect of the predictor from that of the back end,
  - direct quantization + BSC, from the shared PQE cache.

Compression ratios use the raw data size (n_values * 4 bytes) as numerator, so the .npy
header of the input does not favour either side.

FIXED compared to the code in the old repository: the last version ran direct quantization
with gzip while labelling it BSC. The camera-ready Fig. 12 was made with BSC.

Requires the SZ3 command line tool (config.SZ3_BINARY / QB_SZ3).
Output: results/sz3.csv
"""
import os
import shutil
import subprocess

import numpy as np

import config
from experiments.common import ERROR_BOUNDS, finish, make_quantizer, run_tasks, save_results
from qbaseline import data
from qbaseline.entropy_coders import BSC
from qbaseline.experiment import check_error_bound, run_pqe
from qbaseline.predictors import ZeroPredictor

DAT_DIR = os.path.join(config.CACHE_ROOT, "sz3_dat", "ucr_tsca")
SZ3_CACHE_DIR = os.path.join(config.CACHE_ROOT, "sz3", "ucr_tsca")


def write_dat(dataset):
    """Raw little-endian float32, 1D, no header. Returns (path, number of values)."""
    values = np.load(data.dataset_path("normalized", dataset)).reshape(-1)
    name = dataset.split("/")[-1].removesuffix(".npy")
    dat_path = os.path.join(DAT_DIR, f"{name}.dat")
    if not os.path.exists(dat_path):
        values.astype("<f4").tofile(f"{dat_path}.tmp")
        os.replace(f"{dat_path}.tmp", dat_path)
    return dat_path, values.size


def nopred_bin_total(dat_path, error_bound):
    """
    Smallest power of two of quantization bins that covers every value without prediction.
    SZ3 quantizes to round(x / (2 * error_bound)) within +-QuantizationBinTotal / 2.
    """
    max_abs = float(np.max(np.abs(np.fromfile(dat_path, dtype="<f4"))))
    needed = 2 * (int(np.ceil(max_abs / (2 * error_bound))) + 2)
    return max(65536, 1 << (needed - 1).bit_length())


def run_sz3(dataset, error_bound, nopred=False):
    dat_path, n_values = write_dat(dataset)
    name = dataset.split("/")[-1].removesuffix(".npy")
    prefix = os.path.join(SZ3_CACHE_DIR, f"{name}_e{error_bound}" + ("_nopred" if nopred else ""))
    compressed_path, recon_path = f"{prefix}.sz", f"{prefix}.out"

    if not (os.path.exists(compressed_path) and os.path.exists(recon_path)):
        command = [config.SZ3_BINARY, "-f", "-i", dat_path, "-z", f"{compressed_path}.tmp", "-o", f"{recon_path}.tmp",
                   "-1", str(n_values), "-M", "ABS", str(error_bound)]
        if nopred:
            config_path = f"{prefix}.config"
            with open(config_path, "w") as f:
                f.write("[GlobalSettings]\nCmprAlgo = ALGO_NOPRED\n\n[AlgoSettings]\n"
                        f"QuantizationBinTotal = {nopred_bin_total(dat_path, error_bound)}\n")
            command += ["-c", config_path]
        subprocess.run(command, check=True, capture_output=True)
        os.replace(f"{compressed_path}.tmp", compressed_path)
        os.replace(f"{recon_path}.tmp", recon_path)

    original = np.fromfile(dat_path, dtype="<f4").astype(np.float64)
    reconstruction = np.fromfile(recon_path, dtype="<f4")
    if reconstruction.size != original.size:
        raise RuntimeError(f"{recon_path}: {reconstruction.size} values, expected {original.size}")

    max_error = float(np.max(np.abs(original - reconstruction)))
    check_error_bound(max_error, error_bound, f"{dataset} SZ3{' nopred' if nopred else ''}")
    return os.path.getsize(compressed_path), max_error


def run_one(dataset, error_bound):
    _, n_values = write_dat(dataset)
    raw_size = n_values * 4

    sz3_size, sz3_max_error = run_sz3(dataset, error_bound)
    nopred_size, nopred_max_error = run_sz3(dataset, error_bound, nopred=True)
    quant = run_pqe(dataset, ZeroPredictor(make_quantizer(error_bound)), [BSC()], compute_stats=False)[0]

    return [{
        "dataset": dataset.split("/")[-1].removesuffix(".npy"),
        "error_bound": error_bound,
        "n_values": n_values,
        "raw_size": raw_size,
        "sz3_size": sz3_size,
        "sz3_nopred_size": nopred_size,
        "quant_bsc_size": quant["comp_size"],
        "ratio_sz3": raw_size / sz3_size,
        "ratio_sz3_nopred": raw_size / nopred_size,
        "ratio_quant_bsc": raw_size / quant["comp_size"],
        "max_error_sz3": sz3_max_error,
        "max_error_sz3_nopred": nopred_max_error,
        "max_error_quant_bsc": quant["max_error"],
    }]


def main():
    if shutil.which(config.SZ3_BINARY) is None:
        raise SystemExit(f"SZ3 not found ({config.SZ3_BINARY!r}); set QB_SZ3 to the sz3 binary")

    data.prepare_datasets()
    os.makedirs(DAT_DIR, exist_ok=True)
    os.makedirs(SZ3_CACHE_DIR, exist_ok=True)

    datasets = data.list_datasets("ucr_tsca")
    for dataset in datasets:  # write the .dat files up front, not concurrently
        write_dat(dataset)

    tasks = [(f"{dataset} e{error_bound}", run_one, (dataset, error_bound))
             for dataset in datasets for error_bound in ERROR_BOUNDS]
    rows, failed = run_tasks(tasks)
    save_results(rows, "sz3.csv", ["dataset", "error_bound"])
    finish(failed)


if __name__ == "__main__":
    main()
