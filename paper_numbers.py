"""
Every number quoted in the text of the paper (final camera-ready version), recomputed from
results/*.csv and printed next to the published value. "<- differs" marks a mismatch after
rounding to the precision used in the paper.

Sections whose CSV is missing are skipped. Usage:  python paper_numbers.py
"""
import os

import numpy as np
import pandas as pd

import config

UCR = "ucr_tsca/"
APPLIANCE_DATASETS = ["Computers", "ElectricDevices", "LargeKitchenAppliances", "RefrigerationDevices", "ScreenType",
                      "SmallKitchenAppliances", "ACSF1", "HouseTwenty", "PLAID"]


def load_csv(file_name):
    path = os.path.join(config.RESULTS_DIR, file_name)
    if not os.path.exists(path):
        print(f"\n(skipping {file_name}: not found)")
        return None
    return pd.read_csv(path)


def header(title):
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")
    print(f"{'':52s} {'paper':>11s} {'now':>11s}")


def show(label, paper, now, fmt="{:.2f}"):
    def text(value):
        if value is None:
            return "-"
        if isinstance(value, str):
            return value
        return fmt.format(value)
    marker = "" if paper is None or text(paper) == text(now) else "   <- differs"
    print(f"{label:52s} {text(paper):>11s} {text(now):>11s}{marker}")


def percent(value):
    return f"{100 * value:.0f}%"


def show_percent(label, paper_percent, fraction):
    decimals = len(str(paper_percent).split(".")[1]) if "." in str(paper_percent) else 0
    now = f"{100 * fraction:.{decimals}f}%"
    marker = "" if f"{paper_percent}%" == now else "   <- differs"
    print(f"{label:52s} {str(paper_percent) + '%':>11s} {now:>11s}{marker}")


def ratios_by_predictor(df, error_bound, entropy_coder="bsc"):
    """One row per dataset, one column per predictor (compression ratio)."""
    subset = df[(df["error_bound"] == error_bound) & (df["entropy_coder"] == entropy_coder)]
    return subset.pivot_table(index="dataset", columns="predictor", values="comp_ratio")


def main_experiments(main_df):
    ucr = main_df[main_df["dataset"].str.startswith(UCR)]
    print(f"\n(main.csv: {ucr['dataset'].nunique()} UCR-TSCA datasets; the paper says 128)")

    header("Section V-B: entropy coders")
    best = ucr.loc[ucr.groupby(["dataset", "error_bound", "predictor"])["comp_ratio"].idxmax()]
    n_coders = ucr["entropy_coder"].nunique()
    if n_coders == 4:
        show_percent("BSC is the best entropy coder (all bounds, predictors)", 98.2, (best["entropy_coder"] == "bsc").mean())
    else:
        print(f"(only {n_coders} entropy coder(s) in main.csv; run without --bsc-only for the 99.4%)")

    header("Section V-C / Fig. 6: win rate of direct quantization (BSC)")
    paper = {1e-5: (12, 39), 1e-3: (10, 55), 1e-1: (64, 98)}
    for error_bound, (paper_lorenzo, paper_nlms) in paper.items():
        table = ratios_by_predictor(ucr, error_bound)
        show_percent(f"quant beats Lorenzo, delta = {error_bound:g}", paper_lorenzo, (table["quant"] > table["lorenzo"]).mean())
        show_percent(f"quant beats NLMS,    delta = {error_bound:g}", paper_nlms, (table["quant"] > table["nlms-32"]).mean())

    header("Section V-C / Fig. 5: R^2 of log10(compression ratio) vs. entropy (delta = 0.1, BSC)")
    paper_r2 = {"quant": [0.06, 0.28, 0.33, 0.78], "lorenzo": [0.76, 0.76, 0.77, 0.83], "nlms-32": [0.95, 0.94, 0.95, 0.95]}
    subset = ucr[(ucr["error_bound"] == 0.1) & (ucr["entropy_coder"] == "bsc")]
    for predictor, values in paper_r2.items():
        rows = subset[subset["predictor"] == predictor]
        for column, paper_value in zip(["entropy", "cont_entr_1", "cont_entr_2", "cont_entr_4"], values):
            x, y = rows[column].values, np.log10(rows["comp_ratio"].values)
            mask = np.isfinite(x) & np.isfinite(y)
            show(f"{predictor:8s} {column}", paper_value, np.corrcoef(x[mask], y[mask])[0, 1] ** 2)

    header("Section V-D: specific datasets (BSC)")
    fine = ratios_by_predictor(ucr, 1e-5)
    factors = [fine.loc[f"{UCR}{name}.npy", "quant"] / fine.loc[f"{UCR}{name}.npy", "nlms-32"]
               for name in ["SmallKitchenAppliances", "Computers", "ScreenType"]]
    now = f"{min(factors):.1f}-{max(factors):.1f}"
    print(f"{'quant / NLMS, SmallKitchenAppl./Computers/ScreenType':52s} {'9.5-11.9':>11s} {now:>11s}"
          f"{'' if now == '9.5-11.9' else '   <- differs'}")
    appliances = fine.loc[[f"{UCR}{name}.npy" for name in APPLIANCE_DATASETS if f"{UCR}{name}.npy" in fine.index]]
    advantage = appliances["quant"] / appliances["lorenzo"]
    show(f"max quant / Lorenzo on appliance data, 1e-5 ({advantage.idxmax().split('/')[-1][:-4]})", 1.43, advantage.max())
    row = fine.loc[f"{UCR}StarLightCurves.npy"]
    show("StarLightCurves, Lorenzo / quant, delta = 1e-5", 3.18, row["lorenzo"] / row["quant"])
    show("StarLightCurves, NLMS / quant,    delta = 1e-5", 1.70, row["nlms-32"] / row["quant"])

    wins_everywhere = None
    for error_bound in [1e-5, 1e-3, 1e-1]:
        table = ratios_by_predictor(ucr, error_bound)
        wins = (table["quant"] > table["lorenzo"]) & (table["quant"] > table["nlms-32"])
        wins_everywhere = wins if wins_everywhere is None else wins_everywhere & wins
    winners = sorted(d.split("/")[-1][:-4] for d in wins_everywhere[wins_everywhere].index
                     if d.split("/")[-1][:-4] in APPLIANCE_DATASETS)
    print(f"{'appliance datasets where quant beats both at all bounds':52s}")
    print(f"    paper: SmallKitchenAppliances, RefrigerationDevices, ACSF1")
    print(f"    now:   {', '.join(winners) or '(none)'}")

    header("Section V-E: RMSE(NLMS) / RMSE(quant), over datasets")
    bsc = ucr[ucr["entropy_coder"] == "bsc"]
    for error_bound in [1e-5, 1e-3, 1e-1]:
        rmse = bsc[bsc["error_bound"] == error_bound].pivot_table(index="dataset", columns="predictor", values="rmse")
        ratio = rmse["nlms-32"] / rmse["quant"]
        outside = ratio[(ratio < 0.9) | (ratio > 1.1)]
        print(f"delta = {error_bound:g}: range [{ratio.min():.3f}, {ratio.max():.3f}], median {ratio.median():.3f}, "
              f"{len(outside)} outside [0.9, 1.1]")
    print("    paper: 1e-5 and 1e-3: all in [0.98, 1.09], median 1.00;"
          " 0.1: all but 5 in [0.9, 1.1], median 1.001, exceptions above 0.8")


def lfzip_table(df):
    header("Table 1: LFZip datasets (BSC)")
    paper = {  # (measured reimpl., direct quantization)
        ("acc", 1e-3): (3.60, 3.41), ("acc", 1e-2): (5.92, 5.80), ("acc", 1e-1): (13.14, 13.88),
        ("dna", 1e-3): (3.03, 4.58), ("dna", 1e-2): (4.44, 4.69), ("dna", 1e-1): (8.31, 9.25),
        ("gas", 1e-3): (25.88, 23.87), ("gas", 1e-2): (56.68, 87.88), ("gas", 1e-1): (143.89, 367.70),
        ("gyr", 1e-3): (6.35, 5.57), ("gyr", 1e-2): (13.28, 13.03), ("gyr", 1e-1): (31.77, 37.67),
        ("pow", 1e-3): (4.11, 5.44), ("pow", 1e-2): (7.19, 10.87), ("pow", 1e-1): (17.21, 30.16),
        ("ppg", 1e-3): (3.20, 2.48), ("ppg", 1e-2): (5.27, 3.00), ("ppg", 1e-1): (9.11, 5.57),
        ("ppg", 1.0): (15.54, 13.53), ("ppg", 10.0): (29.08, 38.73),
    }
    for _, row in df.iterrows():
        paper_measured, paper_quant = paper.get((row["dataset"], row["error_bound"]), (None, None))
        show(f"{row['dataset']} {row['error_bound']:g}  NLMS (measured reimpl.)", paper_measured, row["nlms_measured"])
        show(f"{row['dataset']} {row['error_bound']:g}  direct quantization", paper_quant, row["quant"])

    standard = df[df["error_bound"].isin([1e-3, 1e-2, 1e-1])].copy()
    standard["best_lfzip"] = np.fmax(standard["lfzip_reported"], standard["nlms_measured"])
    quant_best = standard["quant"] > standard["best_lfzip"]
    show("quant best (vs. max of reported, measured), all", "9 of 18", f"{quant_best.sum()} of {len(standard)}")
    at_coarse = quant_best[standard["error_bound"] == 1e-1]
    show("quant best, delta = 0.1", "5 of 6", f"{at_coarse.sum()} of {len(at_coarse)}")


def sz3(df):
    header("Section V-G / Fig. 12: quant + BSC better than SZ3")
    gain = df["ratio_quant_bsc"] / df["ratio_sz3"]
    for error_bound, paper_percent in [(1e-5, 31), (1e-3, 36), (1e-1, 92)]:
        show_percent(f"delta = {error_bound:g}", paper_percent, (gain[df["error_bound"] == error_bound] > 1).mean())


def zfp(df):
    header("Section V-G: ZFP")
    worse_1d = (df["ratio_zfp"] < df["ratio_quant_bsc"]).all() and (df["ratio_zfp_tuned"].fillna(0) < df["ratio_quant_bsc"]).all()
    show("ZFP 1D worse than quant + BSC everywhere", "yes", "yes" if worse_1d else "no")
    for error_bound, paper_percent in [(1e-5, 3), (1e-3, 0), (1e-1, 0)]:
        subset = df[df["error_bound"] == error_bound]
        show_percent(f"ZFP 2D tuned better, delta = {error_bound:g}", paper_percent,
                     (subset["ratio_zfp_2d_tuned"] > subset["ratio_quant_bsc"]).mean())


def concat_vs_reset(df):
    header("Appendix A / Fig. 13: share of datasets where concatenation compresses better")
    wide = df.pivot_table(index=["dataset", "entropy_coder", "error_bound"], columns="reset_after_each",
                          values="comp_ratio").dropna()
    gain = wide[False] / wide[True]
    paper = {1e-5: [88, 64, 62, 65], 1e-3: [88, 64, 58, 54], 1e-1: [91, 21, 36, 7]}
    for error_bound, values in paper.items():
        for coder, paper_percent in zip(["huffman", "gzip", "zstd", "bsc"], values):
            selection = gain[(gain.index.get_level_values("error_bound") == error_bound) &
                             (gain.index.get_level_values("entropy_coder") == coder)]
            show_percent(f"delta = {error_bound:g}, {coder}", paper_percent, (selection > 1).mean())

    small_bounds = gain[gain.index.get_level_values("error_bound") < 0.1]
    largest_median = small_bounds.groupby(level=["error_bound", "entropy_coder"]).median().max()
    show("largest median gain at 1e-5 / 1e-3 (\"at most 7%\")", "7%", f"{100 * (largest_median - 1):.0f}%")
    bsc_coarse = gain[(gain.index.get_level_values("error_bound") == 0.1) & (gain.index.get_level_values("entropy_coder") == "bsc")]
    show("BSC, 0.1: reset better in median by (\"around 11%\")", "11%", f"{100 * (1 / bsc_coarse.median() - 1):.0f}%")

    header("Appendix A: direct quantization vs. NLMS with resets (BSC)")
    main = load_csv("main.csv")
    if main is None:
        return
    quant = main[(main["predictor"] == "quant") & (main["entropy_coder"] == "bsc")].set_index(["dataset", "error_bound"])["comp_ratio"]
    bsc = wide.xs("bsc", level="entropy_coder")
    for error_bound, paper_reset, paper_both in [(1e-5, 43, 36), (1e-3, 55, 51), (1e-1, 96, 96)]:
        at_bound = bsc.xs(error_bound, level="error_bound")
        q = quant.xs(error_bound, level="error_bound").reindex(at_bound.index)
        show_percent(f"quant beats reset NLMS, delta = {error_bound:g}", paper_reset, (q > at_bound[True]).mean())
        show_percent(f"quant beats better of both, delta = {error_bound:g}", paper_both, (q > np.maximum(at_bound[True], at_bound[False])).mean())


def resources(stage_df):
    header("Appendix B / Fig. 15: entropy coding share of runtime, StarLightCurves, delta = 0.1")
    end_to_end = load_csv("resources_end_to_end.csv")
    if end_to_end is None:
        return
    subset = end_to_end[(end_to_end["dataset"] == f"{UCR}StarLightCurves.npy") & (end_to_end["error_bound"] == 0.1)]
    for _, row in subset.iterrows():
        print(f"{row['predictor']:8s} + {row['entropy_coder']:5s}: compression {row['compression_s']:7.1f} s "
              f"({percent(row['entropy_coding_share_compression'])} coding), decompression {row['decompression_s']:7.1f} s "
              f"({percent(row['entropy_coding_share_decompression'])} coding)")


def main():
    main_df = load_csv("main.csv")
    if main_df is not None:
        main_experiments(main_df)

    for file_name, function in [("lfzip_table.csv", lfzip_table), ("sz3.csv", sz3), ("zfp.csv", zfp),
                                ("concat_vs_reset.csv", concat_vs_reset), ("resources_per_stage.csv", resources)]:
        df = load_csv(file_name)
        if df is not None:
            function(df)


if __name__ == "__main__":
    main()