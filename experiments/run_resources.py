"""
Runtime and memory per pipeline stage (Appendix B; Figs. 15, 16), on ACSF1 and StarLightCurves.
Run on its own, after all other experiments and with nothing else running: concurrent load
distorts the timings.

Stages:
    predict      .npy original  -> .npy deltas        (quantization + prediction, Python)
    encode       .npy deltas    -> compressed file     (entropy coder)
    decode       compressed     -> .npy deltas         (entropy coder)
    reconstruct  .npy deltas    -> .npy reconstruction (Python)

Every run of a stage happens in its own freshly spawned process.

Timing runs (REPEATS per stage, no instrumentation):
    wall_s          time.perf_counter() around the stage, including file I/O
    cpu_self_s      user + system CPU time of the worker process (Python stages, Huffman)
    cpu_children_s  user + system CPU time of child processes (the gzip / zstd / bsc binaries)
Files are in the page cache after the first repeat, so medians describe warm-cache performance.

Memory run (one per stage, separate from the timing runs because the instrumentation costs time):
    external coders (gzip, zstd, bsc): peak RSS of the coder binary, via GNU time (%M).
        RUSAGE_CHILDREN cannot be used here: on Linux, a child's recorded peak RSS includes
        the RSS of the process it was exec'd from, i.e. the whole Python worker.
    Python stages (predict, reconstruct, Huffman): peak of Python-level allocations via
        tracemalloc, which includes numpy arrays but not the interpreter itself.

Checkpointing: the measurements of every (dataset, predictor, error bound) are written to
<CACHE_ROOT>/resources/raw/ as soon as they are complete and skipped on the next run.
To re-measure a configuration, delete its file.

Requires GNU time (config.GNU_TIME / QB_GNU_TIME).
Output: results/resources_raw.csv, resources_per_stage.csv, resources_end_to_end.csv
"""
import multiprocessing as mp
import os
import resource
import shutil
import sys
import time
import tracemalloc

import numpy as np
import pandas as pd

import config
from qbaseline import data
from qbaseline.entropy_coders import BSC, GZip, HuffmanCompressor, Zstd
from qbaseline.predictors import NLMSPredictor, SimpleLorenzoPredictor, ZeroPredictor
from qbaseline.quantizers import LinearQuantizer

OUTPUT_DIR = os.path.join(config.CACHE_ROOT, "resources")
GNU_TIME_PATH = config.GNU_TIME

BENCHMARK_DATASETS = ["ucr_tsca/ACSF1.npy", "ucr_tsca/StarLightCurves.npy"]
ERROR_BOUNDS = [1e-5, 1e-3, 1e-1]
PREDICTORS = ["quant", "lorenzo", "nlms-32"]
ENTROPY_CODERS = ["gzip", "zstd", "bsc"]
REPEATS = 3

# Coders that run as a separate binary
EXTERNAL_CODERS = {"gzip", "zstd", "bsc"}


def make_predictor(predictor_name, error_bound):
    quantizer = LinearQuantizer(np.float32().dtype, np.int32().dtype, error_bound)
    if predictor_name == "quant":
        return ZeroPredictor(quantizer)
    if predictor_name == "lorenzo":
        return SimpleLorenzoPredictor(quantizer)
    if predictor_name == "nlms-32":
        return NLMSPredictor(quantizer)
    raise ValueError(f"Unknown predictor {predictor_name}")


def make_entropy_coder(entropy_coder_name):
    if entropy_coder_name == "huffman":
        return HuffmanCompressor()
    if entropy_coder_name == "gzip":
        return GZip()
    if entropy_coder_name == "zstd":
        return Zstd()
    if entropy_coder_name == "bsc":
        return BSC()
    raise ValueError(f"Unknown entropy coder {entropy_coder_name}")


def execute_stage(stage, predictor, entropy_coder, input_path, output_path):
    if stage == "predict":
        predictor.predict(input_path, output_path)
    elif stage == "encode":
        entropy_coder.encode(input_path, output_path)
    elif stage == "decode":
        entropy_coder.decode(input_path, output_path)
    elif stage == "reconstruct":
        predictor.reconstruct(input_path, output_path)
    else:
        raise ValueError(f"Unknown stage {stage}")


def run_timing(stage, predictor_name, entropy_coder_name, error_bound, input_path, output_path, result_queue):
    """Runs in a freshly spawned process. Times exactly one stage, without instrumentation."""
    # The predictors print a lot; keep that out of the terminal.
    sys.stdout = open(os.devnull, "w")  # keep child output out of the terminal

    predictor = make_predictor(predictor_name, error_bound)
    entropy_coder = make_entropy_coder(entropy_coder_name) if entropy_coder_name else None

    self_before = resource.getrusage(resource.RUSAGE_SELF)
    children_before = resource.getrusage(resource.RUSAGE_CHILDREN)
    start = time.perf_counter()

    execute_stage(stage, predictor, entropy_coder, input_path, output_path)

    wall = time.perf_counter() - start
    self_after = resource.getrusage(resource.RUSAGE_SELF)
    children_after = resource.getrusage(resource.RUSAGE_CHILDREN)

    result_queue.put({
        "wall_s": wall,
        "cpu_self_s": (self_after.ru_utime - self_before.ru_utime) + (self_after.ru_stime - self_before.ru_stime),
        "cpu_children_s": (children_after.ru_utime - children_before.ru_utime) + (children_after.ru_stime - children_before.ru_stime),
    })


def run_memory(stage, predictor_name, entropy_coder_name, error_bound, input_path, output_path, result_queue):
    """Runs in a freshly spawned process. Measures the peak memory of exactly one stage."""
    sys.stdout = open(os.devnull, "w")  # keep child output out of the terminal

    predictor = make_predictor(predictor_name, error_bound)
    entropy_coder = make_entropy_coder(entropy_coder_name) if entropy_coder_name else None

    if stage in ("encode", "decode") and entropy_coder_name in EXTERNAL_CODERS:
        # GNU time writes the peak RSS of the binary in kB to time_output_path.
        time_output_path = output_path + ".maxrss"
        entropy_coder.command_prefix = [GNU_TIME_PATH, "-f", "%M", "-o", time_output_path]

        execute_stage(stage, predictor, entropy_coder, input_path, output_path)

        with open(time_output_path) as f:
            peak_kb = int(f.read().strip().splitlines()[-1])
        os.remove(time_output_path)
        result_queue.put({"peak_memory_bytes": peak_kb * 1024, "memory_method": "gnu_time_maxrss"})
    else:
        tracemalloc.start()
        execute_stage(stage, predictor, entropy_coder, input_path, output_path)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        result_queue.put({"peak_memory_bytes": peak_bytes, "memory_method": "tracemalloc_peak"})


def run_in_fresh_process(target, args):
    context = mp.get_context("spawn")
    result_queue = context.Queue()
    process = context.Process(target=target, args=(*args, result_queue))
    process.start()
    result = result_queue.get()
    process.join()
    return result


def measure(stage, dataset, predictor_name, entropy_coder_name, error_bound, input_path, output_path):
    """REPEATS timing runs plus one memory run of a stage. Returns one row per timing run."""
    args = (stage, predictor_name, entropy_coder_name, error_bound, input_path, output_path)

    timings = [run_in_fresh_process(run_timing, args) for _ in range(REPEATS)]
    memory = run_in_fresh_process(run_memory, args)

    rows = []
    for repeat, timing in enumerate(timings):
        rows.append({
            "dataset": dataset,
            "predictor": predictor_name,
            "error_bound": error_bound,
            "entropy_coder": entropy_coder_name or "-",
            "stage": stage,
            "repeat": repeat,
            **timing,
            **memory,
        })

    median_wall = np.median([timing["wall_s"] for timing in timings])
    print(f"{dataset} {predictor_name} {error_bound} {entropy_coder_name or '-'} {stage}: "
          f"median {median_wall:.4f} s, peak {memory['peak_memory_bytes'] / 1e6:.2f} MB", file=sys.stderr)
    return rows


def get_checkpoint_path(dataset, predictor_name, error_bound):
    dataset_name = dataset.replace("/", "__").removesuffix(".npy")
    return os.path.join(OUTPUT_DIR, "raw", f"{dataset_name}_{predictor_name}_{error_bound}.csv")


def benchmark_configuration(dataset, predictor_name, error_bound, normalized_datasets_root):
    """All stages and entropy coders for one (dataset, predictor, error bound). Returns the raw rows."""
    dataset_path = os.path.join(normalized_datasets_root, dataset)
    dataset_name = os.path.basename(dataset).removesuffix(".npy")
    work_dir = os.path.join(OUTPUT_DIR, "tmp", f"{dataset_name}_{predictor_name}_{error_bound}")
    os.makedirs(work_dir, exist_ok=True)

    original = np.load(dataset_path)
    deltas_path = os.path.join(work_dir, "deltas.npy")
    recon_path = os.path.join(work_dir, "recon.npy")

    # Prediction and reconstruction do not depend on the entropy coder: measure once.
    rows = []
    rows += measure("predict", dataset, predictor_name, None, error_bound, dataset_path, deltas_path)
    rows += measure("reconstruct", dataset, predictor_name, None, error_bound, deltas_path, recon_path)

    max_error = np.max(np.abs(np.load(recon_path).astype(np.float64) - original))
    if max_error > error_bound:
        print(f"WARNING: {dataset} {predictor_name} {error_bound}: max error {max_error}", file=sys.stderr)

    for entropy_coder_name in ENTROPY_CODERS:
        compressed_path = os.path.join(work_dir, f"compressed_{entropy_coder_name}")
        decoded_path = os.path.join(work_dir, f"decoded_{entropy_coder_name}.npy")

        rows += measure("encode", dataset, predictor_name, entropy_coder_name, error_bound,
                        deltas_path, compressed_path)
        rows += measure("decode", dataset, predictor_name, entropy_coder_name, error_bound,
                        compressed_path, decoded_path)

        if not np.array_equal(np.load(decoded_path), np.load(deltas_path)):
            print(f"WARNING: {dataset} {predictor_name} {error_bound} {entropy_coder_name}: "
                  f"decoded deltas differ from encoded deltas", file=sys.stderr)

    for row in rows:
        row["n_values"] = original.size
        row["original_bytes"] = original.nbytes

    shutil.rmtree(work_dir)
    return rows


def summarize(raw_df):
    """
    Median over the timing repeats per stage, plus end-to-end values per configuration:
        compression   = predict + encode
        decompression = decode + reconstruct
    End-to-end peak memory is the maximum over the stages, since they run one after another.
    Throughput is in MB of original (uncompressed float32) data per second, for all stages.
    """
    stage_df = (raw_df
                .groupby(["dataset", "predictor", "error_bound", "entropy_coder", "stage"])
                .agg(wall_s=("wall_s", "median"),
                     cpu_self_s=("cpu_self_s", "median"),
                     cpu_children_s=("cpu_children_s", "median"),
                     peak_memory_bytes=("peak_memory_bytes", "first"),
                     memory_method=("memory_method", "first"),
                     n_values=("n_values", "first"),
                     original_bytes=("original_bytes", "first"))
                .reset_index())
    stage_df["throughput_mb_s"] = stage_df["original_bytes"] / 1e6 / stage_df["wall_s"]

    end_to_end_rows = []
    encode_rows = stage_df[stage_df["stage"] == "encode"]
    for _, encode in encode_rows.iterrows():
        same_config = ((stage_df["dataset"] == encode["dataset"]) &
                       (stage_df["predictor"] == encode["predictor"]) &
                       (stage_df["error_bound"] == encode["error_bound"]))

        predict = stage_df[same_config & (stage_df["stage"] == "predict")].iloc[0]
        reconstruct = stage_df[same_config & (stage_df["stage"] == "reconstruct")].iloc[0]
        decode = stage_df[same_config & (stage_df["stage"] == "decode") &
                          (stage_df["entropy_coder"] == encode["entropy_coder"])].iloc[0]

        compression_s = predict["wall_s"] + encode["wall_s"]
        decompression_s = decode["wall_s"] + reconstruct["wall_s"]
        end_to_end_rows.append({
            "dataset": encode["dataset"],
            "predictor": encode["predictor"],
            "error_bound": encode["error_bound"],
            "entropy_coder": encode["entropy_coder"],
            "n_values": encode["n_values"],
            "compression_s": compression_s,
            "decompression_s": decompression_s,
            "compression_mb_s": encode["original_bytes"] / 1e6 / compression_s,
            "decompression_mb_s": encode["original_bytes"] / 1e6 / decompression_s,
            "entropy_coding_share_compression": encode["wall_s"] / compression_s,
            "entropy_coding_share_decompression": decode["wall_s"] / decompression_s,
            "compression_peak_memory_bytes": max(predict["peak_memory_bytes"], encode["peak_memory_bytes"]),
            "decompression_peak_memory_bytes": max(decode["peak_memory_bytes"], reconstruct["peak_memory_bytes"]),
        })

    return stage_df, pd.DataFrame(end_to_end_rows)


def main():
    if not os.path.exists(GNU_TIME_PATH):
        sys.exit(f"GNU time not found at {GNU_TIME_PATH} (needed for the memory of the entropy coder binaries).")

    data.prepare_datasets()
    normalized_datasets_root = os.path.join(config.DATASETS_ROOT, "normalized")
    os.makedirs(os.path.join(OUTPUT_DIR, "raw"), exist_ok=True)

    checkpoint_paths = []
    for dataset in BENCHMARK_DATASETS:
        for predictor_name in PREDICTORS:
            for error_bound in ERROR_BOUNDS:
                checkpoint_path = get_checkpoint_path(dataset, predictor_name, error_bound)
                checkpoint_paths.append(checkpoint_path)

                if os.path.exists(checkpoint_path):
                    print(f"{dataset} {predictor_name} {error_bound}: already measured, skipping", file=sys.stderr)
                    continue

                rows = benchmark_configuration(dataset, predictor_name, error_bound, normalized_datasets_root)
                pd.DataFrame(rows).to_csv(checkpoint_path, index=False)

    # Only the configurations of the current settings, even if raw/ holds more
    raw_df = pd.concat([pd.read_csv(path) for path in checkpoint_paths], ignore_index=True)
    stage_df, end_to_end_df = summarize(raw_df)

    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    raw_df.to_csv(os.path.join(config.RESULTS_DIR, "resources_raw.csv"), index=False)
    stage_df.to_csv(os.path.join(config.RESULTS_DIR, "resources_per_stage.csv"), index=False)
    end_to_end_df.to_csv(os.path.join(config.RESULTS_DIR, "resources_end_to_end.csv"), index=False)
    print(f"wrote resources_*.csv to {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()
