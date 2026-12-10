"""
Rate-distortion curves (Section V-E; Figs. 8 and 9): 3 predictors x 11 error bounds x BSC
on ACSF1 and StarLightCurves. The bounds 1e-5, 1e-3 and 1e-1 reuse the main experiment's cache.

Output: results/rd.csv
"""
from experiments.common import all_predictors, finish, run_tasks, save_results
from qbaseline import data
from qbaseline.entropy_coders import BSC
from qbaseline.experiment import run_pqe

ERROR_BOUNDS = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]
RD_DATASETS = ["ucr_tsca/ACSF1.npy", "ucr_tsca/StarLightCurves.npy"]


def main():
    data.prepare_datasets()

    tasks = []
    for error_bound in ERROR_BOUNDS:
        for predictor in all_predictors(error_bound):
            for dataset in RD_DATASETS:
                label = f"{dataset} {predictor.get_unique_identifier()} e{error_bound}"
                tasks.append((label, run_pqe, (dataset, predictor, [BSC()], "normalized", False)))

    rows, failed = run_tasks(tasks)
    save_results(rows, "rd.csv", ["dataset", "predictor", "error_bound"])
    finish(failed)


if __name__ == "__main__":
    main()
