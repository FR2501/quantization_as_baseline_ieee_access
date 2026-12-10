"""
Main experiments (Sections V-B to V-F; Figs. 2-6, 11 and most numbers in the text).

UCR-TSCA:  3 predictors x 3 error bounds x 4 entropy coders
Synthetic: 3 predictors x 3 error bounds x BSC, noise level 0.1 (the one in Fig. 11)

Output: results/main.csv, one row per (dataset, predictor, error bound, entropy coder).

Usage:
    python -m experiments.run_main             # everything
    python -m experiments.run_main --bsc-only  # skip Huffman, gzip, zstd (much faster;
                                               # enough for Figs. 3-6, 11 and the win rates)
"""
import argparse

from experiments.common import ERROR_BOUNDS, all_predictors, dataset_size, finish, run_tasks, save_results
from qbaseline import data
from qbaseline.entropy_coders import BSC, GZip, HuffmanCompressor, Zstd
from qbaseline.experiment import run_pqe


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bsc-only", action="store_true", help="only BSC on UCR-TSCA (Fig. 2 needs all coders)")
    args = parser.parse_args()

    data.prepare_datasets()

    ucr_coders = [BSC()] if args.bsc_only else [HuffmanCompressor(), GZip(), Zstd(), BSC()]
    ucr_datasets = data.list_datasets("ucr_tsca")
    synthetic_datasets = [d for d in data.list_datasets("synthetic_datasets") if d.endswith("_noise0.1.npy")]
    print(f"{len(ucr_datasets)} UCR-TSCA datasets, {len(synthetic_datasets)} synthetic datasets")

    tasks = []
    for error_bound in ERROR_BOUNDS:
        for predictor in all_predictors(error_bound):
            label = f"{predictor.get_unique_identifier()} e{error_bound}"
            for dataset in ucr_datasets:
                tasks.append((f"{dataset} {label}", run_pqe, (dataset, predictor, ucr_coders)))
            for dataset in synthetic_datasets:
                tasks.append((f"{dataset} {label}", run_pqe, (dataset, predictor, [BSC()])))

    # Longest tasks first (NLMS on the largest datasets), so they do not end up running alone at the end
    sizes = {dataset: dataset_size(dataset) for dataset in ucr_datasets + synthetic_datasets}
    tasks.sort(key=lambda task: (task[2][1].get_unique_identifier().startswith("nlms"), sizes[task[2][0]]), reverse=True)

    rows, failed = run_tasks(tasks)
    save_results(rows, "main.csv", ["dataset", "predictor", "error_bound", "entropy_coder"])
    finish(failed)


if __name__ == "__main__":
    main()
