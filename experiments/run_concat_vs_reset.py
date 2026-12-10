"""
Concatenated series vs. resetting NLMS at every series boundary (Appendix A; Figs. 13, 14).

NLMS-32 runs on the 2D layout (one row per series) twice: as one stream over all series
(reset_after_each=False), and restarted at the beginning of every row (reset_after_each=True),
each with all four entropy coders.

FIXED compared to the code behind the camera-ready version: both variants took the series
boundaries from the number of series instead of the series length (see predictors.py).

Output: results/concat_vs_reset.csv
"""
import numpy as np

from experiments.common import ERROR_BOUNDS, dataset_size, finish, make_quantizer, run_tasks, save_results
from qbaseline import data
from qbaseline.entropy_coders import BSC, GZip, HuffmanCompressor, Zstd
from qbaseline.experiment import run_pqe
from qbaseline.predictors import NLMSPredictor

STAGE = "normalized_2d"


def run_one(dataset, error_bound, reset_after_each):
    predictor = NLMSPredictor(make_quantizer(error_bound), reset_after_each=reset_after_each)
    rows = run_pqe(dataset, predictor, [HuffmanCompressor(), GZip(), Zstd(), BSC()], stage=STAGE, compute_stats=False)

    n_series, series_length = np.load(data.dataset_path(STAGE, dataset), mmap_mode="r").shape
    for row in rows:
        row["reset_after_each"] = reset_after_each
        row["n_series"] = n_series
        row["series_length"] = series_length
    return rows


def main():
    data.prepare_datasets()
    datasets = data.list_datasets("ucr_tsca", stage=STAGE)
    datasets.sort(key=lambda dataset: dataset_size(dataset, STAGE), reverse=True)

    tasks = [(f"{dataset} e{error_bound} reset={reset}", run_one, (dataset, error_bound, reset))
             for dataset in datasets for error_bound in ERROR_BOUNDS for reset in [True, False]]
    rows, failed = run_tasks(tasks)
    save_results(rows, "concat_vs_reset.csv", ["dataset", "error_bound", "entropy_coder", "reset_after_each"])
    finish(failed)


if __name__ == "__main__":
    main()
