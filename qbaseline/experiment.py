"""
Running one configuration and measuring it.

run_pqe() runs one predictor at one error bound on one dataset, followed by any number of
entropy coders on the same deltas. All coders for one deltas file run in the same task: when
they ran as separate parallel tasks (as in the original code), one task could read the deltas
while another was still writing them.

The entropy coders are lossless, so the reconstruction is computed once from the deltas, and
every coder is checked by decoding its output and comparing it byte by byte with the deltas.
(The original code ran the reconstruction once per coder, which for NLMS dominated the runtime.)

Every file is written under a temporary name and renamed when complete, so an interrupted
run never leaves a truncated file in the cache. Existing files are reused.

Cache layout (file names as in the original code, so old cached results can be copied in):
    <CACHE_ROOT>/pqe/<stage>/<collection>/<name>_<predictor>_<error bound>_deltas.npy
    <CACHE_ROOT>/pqe/<stage>/<collection>/<name>_<predictor>_e<error bound>_<coder>
    <CACHE_ROOT>/pqe/<stage>/<collection>/<name>_<predictor>_e<error bound>_recon.npy
    <CACHE_ROOT>/pqe/<stage>/<collection>/<name>_<predictor>_e<error bound>_<coder>_verified  (empty marker)
A reconstruction cached by the old code (..._<coder>_recon.npy) is used if present.
"""
import json
import os

import numpy as np

import config
from qbaseline import data
from qbaseline.stats import stat_report

STAT_COLUMNS = ["entropy", "int_entropy", "cont_entr_1", "cont_entr_2", "cont_entr_4", "avg_rl"]


def temporary_path(path):
    return f"{path}.tmp"


def write_atomically(function, input_path, output_path):
    """function(input_path, temporary output path), then rename."""
    function(input_path, temporary_path(output_path))
    os.replace(temporary_path(output_path), output_path)


def distortion_metrics(original, reconstruction):
    """
    Max absolute error, RMSE and PSNR, in float64. PSNR uses the value range of the original
    as peak signal (SZ / SDRBench convention).
    """
    original = original.astype(np.float64).reshape(-1)
    reconstruction = reconstruction.astype(np.float64).reshape(-1)
    if original.shape != reconstruction.shape:
        raise RuntimeError(f"reconstruction has shape {reconstruction.shape}, expected {original.shape}")

    error = original - reconstruction
    max_error = float(np.max(np.abs(error)))
    mse = float(np.mean(error ** 2))
    rmse = float(np.sqrt(mse))

    value_range = float(np.max(original) - np.min(original))
    psnr = float("inf") if mse == 0 else float(20 * np.log10(value_range) - 10 * np.log10(mse))

    return max_error, rmse, psnr


def check_error_bound(max_error, error_bound, description):
    if not np.isfinite(max_error) or max_error > error_bound:
        print(f"ERROR BOUND VIOLATED: {description}: max error {max_error:.6g} > {error_bound:g}", flush=True)


def deltas_statistics(deltas_path):
    statistics_path = deltas_path.removesuffix(".npy") + "_stats.json"
    if not os.path.exists(statistics_path):
        report = stat_report(np.load(deltas_path))
        with open(temporary_path(statistics_path), "w") as f:
            json.dump(report, f)
        os.replace(temporary_path(statistics_path), statistics_path)

    with open(statistics_path) as f:
        return json.load(f)


def existing_reconstruction(prefix):
    """The reconstruction for <prefix>, from this code or (named per coder) from the old code, if cached."""
    for path in [f"{prefix}_recon.npy"] + [f"{prefix}_{coder_id}_recon.npy" for coder_id in ["bsc", "zstd", "gzip", "huffman"]]:
        if os.path.exists(path):
            return path
    return None


def verify_lossless(entropy_coder, compressed_path, deltas_path):
    decoded_path = f"{compressed_path}_decoded.npy"
    entropy_coder.decode(compressed_path, decoded_path)
    decoded_bytes = open(decoded_path, "rb").read()
    os.remove(decoded_path)
    if decoded_bytes != open(deltas_path, "rb").read():
        raise RuntimeError(f"{compressed_path}: decoded data differs from the encoded deltas")


def run_pqe(dataset, predictor, entropy_coders, stage="normalized", compute_stats=True):
    """
    dataset: '<collection>/<name>.npy' below <DATASETS_ROOT>/<stage>.
    Returns one row (dict) per entropy coder.

    Compression ratio = size of the input .npy / size of the entropy-coded deltas .npy
    (both including their .npy headers), as in the paper's main experiments.
    """
    collection, file_name = dataset.split("/")
    name = file_name.removesuffix(".npy")
    input_path = data.dataset_path(stage, dataset)
    cache_dir = os.path.join(config.CACHE_ROOT, "pqe", stage, collection)
    os.makedirs(cache_dir, exist_ok=True)

    predictor_id = predictor.get_unique_identifier()
    error_bound = predictor.get_error_bound()

    deltas_path = os.path.join(cache_dir, f"{name}_{predictor_id}_{error_bound}_deltas.npy")
    if not os.path.exists(deltas_path):
        write_atomically(predictor.predict, input_path, deltas_path)

    statistics = deltas_statistics(deltas_path) if compute_stats else {}
    original = np.load(input_path)
    if original.dtype != np.float32:
        raise RuntimeError(f"{dataset}: expected float32, found {original.dtype}")
    original_size = os.path.getsize(input_path)

    prefix = os.path.join(cache_dir, f"{name}_{predictor_id}_e{error_bound}")
    recon_path = existing_reconstruction(prefix)
    if recon_path is None:
        recon_path = f"{prefix}_recon.npy"
        write_atomically(predictor.reconstruct, deltas_path, recon_path)

    max_error, rmse, psnr = distortion_metrics(original, np.load(recon_path))
    check_error_bound(max_error, error_bound, f"{dataset} {predictor_id}")

    rows = []
    for entropy_coder in entropy_coders:
        coder_id = entropy_coder.get_unique_identifier()
        compressed_path = f"{prefix}_{coder_id}"
        verified_path = f"{compressed_path}_verified"

        if not os.path.exists(compressed_path):
            if os.path.exists(verified_path):
                os.remove(verified_path)
            write_atomically(entropy_coder.encode, deltas_path, compressed_path)

        if not (os.path.exists(verified_path) or os.path.exists(f"{compressed_path}_recon.npy")):
            verify_lossless(entropy_coder, compressed_path, deltas_path)
            open(verified_path, "w").close()

        compressed_size = os.path.getsize(compressed_path)

        rows.append({
            "dataset": dataset,
            "predictor": predictor_id,
            "entropy_coder": coder_id,
            "error_bound": error_bound,
            "n_values": original.size,
            "max_abs": float(np.max(np.abs(original))),
            "stddev": float(np.std(original)),
            "orig_size": original_size,
            "comp_size": compressed_size,
            "comp_ratio": original_size / compressed_size,
            "bits_per_value": 8 * compressed_size / original.size,
            "max_error": max_error,
            "rmse": rmse,
            "psnr": psnr,
            **{column: statistics.get(column, np.nan) for column in STAT_COLUMNS},
        })

    ratios = " ".join(f"{row['entropy_coder']}={row['comp_ratio']:.2f}" for row in rows)
    print(f"done: {dataset} {predictor_id} e{error_bound} {ratios}", flush=True)
    return rows


def run_plain_compressor(compressor, dataset, cache_subdir, stage="normalized"):
    """A compressor with compress()/decompress() on files (ZFP). Returns (compressed size, max error)."""
    collection, file_name = dataset.split("/")
    name = file_name.removesuffix(".npy")
    input_path = data.dataset_path(stage, dataset)
    cache_dir = os.path.join(config.CACHE_ROOT, cache_subdir, collection)
    os.makedirs(cache_dir, exist_ok=True)

    compressed_path = os.path.join(cache_dir, f"{name}_{compressor.get_unique_identifier()}")
    recon_path = f"{compressed_path}_recon.npy"

    if not os.path.exists(compressed_path):
        if os.path.exists(recon_path):
            os.remove(recon_path)
        write_atomically(compressor.compress, input_path, compressed_path)
    if not os.path.exists(recon_path):
        write_atomically(compressor.decompress, compressed_path, recon_path)

    max_error, _, _ = distortion_metrics(np.load(input_path), np.load(recon_path))
    return os.path.getsize(compressed_path), max_error