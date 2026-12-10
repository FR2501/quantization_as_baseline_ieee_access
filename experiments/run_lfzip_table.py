"""
Table 1: NLMS + BSC (our reimplementation of LFZip) and direct quantization + BSC on the
six public LFZip datasets, as given (cleaned, not z-normalized; multi-dimensional datasets
flattened). ppg is additionally compressed at error bounds 1 and 10.

Both use 32-bit integer quantization, as stated in Section V-A. (The notebook behind the
camera-ready table stored the quantized values of direct quantization as float32.)

Output: results/lfzip_table.csv, including the values reported by Chandak et al. [4].
"""
from experiments.common import finish, make_quantizer, run_tasks, save_results
from qbaseline import data
from qbaseline.entropy_coders import BSC
from qbaseline.experiment import run_pqe
from qbaseline.predictors import NLMSPredictor, ZeroPredictor

ERROR_BOUNDS = [1e-3, 1e-2, 1e-1]
EXTRA_PPG_BOUNDS = [1.0, 10.0]

# Table 1, column "reported" (Chandak et al., LFZip with NLMS)
REPORTED = {
    ("acc", 1e-3): 3.55, ("acc", 1e-2): 5.86, ("acc", 1e-1): 12.71,
    ("dna", 1e-3): 3.04, ("dna", 1e-2): 4.48, ("dna", 1e-1): 8.40,
    ("gas", 1e-3): 31.56, ("gas", 1e-2): 101.48, ("gas", 1e-1): 252.55,
    ("gyr", 1e-3): 6.05, ("gyr", 1e-2): 12.26, ("gyr", 1e-1): 28.77,
    ("pow", 1e-3): 4.17, ("pow", 1e-2): 7.37, ("pow", 1e-1): 17.98,
    ("ppg", 1e-3): 3.18, ("ppg", 1e-2): 5.28, ("ppg", 1e-1): 9.13,
}


def run_one(dataset, error_bound):
    quantizer = make_quantizer(error_bound)
    nlms = run_pqe(dataset, NLMSPredictor(quantizer), [BSC()], stage="cleaned", compute_stats=False)[0]
    quant = run_pqe(dataset, ZeroPredictor(quantizer), [BSC()], stage="cleaned", compute_stats=False)[0]

    name = dataset.split("/")[-1].removesuffix(".npy")
    return [{
        "dataset": name,
        "error_bound": error_bound,
        "lfzip_reported": REPORTED.get((name, error_bound)),
        "nlms_measured": nlms["comp_ratio"],
        "quant": quant["comp_ratio"],
        "max_error_nlms": nlms["max_error"],
        "max_error_quant": quant["max_error"],
    }]


def main():
    data.prepare_datasets()
    datasets = data.list_datasets("lfzip", stage="cleaned")
    if not datasets:
        raise SystemExit(f"no LFZip datasets in {data.collection_dir('raw', 'lfzip')}")

    tasks = []
    for dataset in datasets:
        bounds = ERROR_BOUNDS + (EXTRA_PPG_BOUNDS if dataset.endswith("ppg.npy") else [])
        for error_bound in bounds:
            tasks.append((f"{dataset} e{error_bound}", run_one, (dataset, error_bound)))

    rows, failed = run_tasks(tasks)
    save_results(rows, "lfzip_table.csv", ["dataset", "error_bound"])
    finish(failed)


if __name__ == "__main__":
    main()
