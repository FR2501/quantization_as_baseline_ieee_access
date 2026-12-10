"""
ZFP vs. direct quantization + BSC on UCR-TSCA (Section V-G, text only).

For every dataset and error bound:
  - ZFP (zfpy, fixed-accuracy mode) on the concatenated 1D array, at the nominal tolerance,
  - the same with the loosest power-of-two tolerance whose measured max error still stays
    within the bound ("tuned"; an oracle that favours ZFP),
  - both again on the 2D layout (one row per series),
  - direct quantization + BSC, from the shared PQE cache.

Compression ratios use the raw data size (n_values * 4 bytes) as numerator.

Requires zfpy. Output: results/zfp.csv
"""
import numpy as np

from experiments.common import ERROR_BOUNDS, finish, make_quantizer, run_tasks, save_results
from qbaseline import data
from qbaseline.compressors import ZFPCompressor
from qbaseline.entropy_coders import BSC
from qbaseline.experiment import run_pqe, run_plain_compressor
from qbaseline.predictors import ZeroPredictor

# Safety stop for the tolerance search. The data is z-normalized, so a tolerance of 2^4 = 16
# zeroes everything long before that.
MAX_TOLERANCE_EXPONENT = 4


def run_zfp(dataset, tolerance, series_length=None):
    return run_plain_compressor(ZFPCompressor(tolerance, series_length=series_length), dataset, "zfp")


def run_zfp_tuned(dataset, error_bound, series_length=None):
    """
    Loosest zfp tolerance whose measured max error stays within error_bound.

    zfp's fixed-accuracy mode only uses floor(log2(tolerance)), so every tolerance in
    [2^m, 2^(m+1)) gives the same stream. This steps through the powers of two, starting at
    the one the nominal bound maps to, and stops at the first one that violates the bound.
    Returns (compressed size, max error, tolerance), or None if even the nominal one violates it.
    """
    exponent = int(np.floor(np.log2(error_bound)))
    best = None
    while exponent < MAX_TOLERANCE_EXPONENT:
        tolerance = 2.0 ** exponent
        compressed_size, max_error = run_zfp(dataset, tolerance, series_length)
        if max_error > error_bound:
            break
        best = (compressed_size, max_error, tolerance)
        exponent += 1
    return best


def run_one(dataset, error_bound):
    shape_2d = np.load(data.dataset_path("normalized_2d", dataset), mmap_mode="r").shape
    n_values, series_length = shape_2d[0] * shape_2d[1], shape_2d[1]
    raw_size = n_values * 4

    zfp_size, zfp_max_error = run_zfp(dataset, error_bound)
    zfp_2d_size, zfp_2d_max_error = run_zfp(dataset, error_bound, series_length)
    tuned = run_zfp_tuned(dataset, error_bound) or (np.nan, np.nan, np.nan)
    tuned_2d = run_zfp_tuned(dataset, error_bound, series_length) or (np.nan, np.nan, np.nan)
    quant = run_pqe(dataset, ZeroPredictor(make_quantizer(error_bound)), [BSC()], compute_stats=False)[0]

    return [{
        "dataset": dataset.split("/")[-1].removesuffix(".npy"),
        "error_bound": error_bound,
        "n_values": n_values,
        "series_length": series_length,
        "raw_size": raw_size,
        "ratio_zfp": raw_size / zfp_size,
        "ratio_zfp_tuned": raw_size / tuned[0],
        "ratio_zfp_2d": raw_size / zfp_2d_size,
        "ratio_zfp_2d_tuned": raw_size / tuned_2d[0],
        "ratio_quant_bsc": raw_size / quant["comp_size"],
        "zfp_tuned_tolerance": tuned[2],
        "zfp_2d_tuned_tolerance": tuned_2d[2],
        "max_error_zfp": zfp_max_error,
        "max_error_zfp_2d": zfp_2d_max_error,
        "max_error_quant_bsc": quant["max_error"],
    }]


def main():
    data.prepare_datasets()
    datasets = data.list_datasets("ucr_tsca", stage="normalized_2d")

    tasks = [(f"{dataset} e{error_bound}", run_one, (dataset, error_bound))
             for dataset in datasets for error_bound in ERROR_BOUNDS]
    rows, failed = run_tasks(tasks)
    save_results(rows, "zfp.csv", ["dataset", "error_bound"])
    finish(failed)


if __name__ == "__main__":
    main()
