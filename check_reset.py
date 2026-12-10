"""
Follow-up to Appendix A: does direct quantization also beat NLMS when NLMS is reset per series?
Reads results/main.csv and results/concat_vs_reset.csv. Usage:  python check_reset.py
"""
import os

import numpy as np
import pandas as pd

import config

main = pd.read_csv(os.path.join(config.RESULTS_DIR, "main.csv"))
reset = pd.read_csv(os.path.join(config.RESULTS_DIR, "concat_vs_reset.csv"))
main = main[main["dataset"].str.startswith("ucr_tsca/")]

# BSC best entropy coder, one decimal (Section V-B)
best = main.loc[main.groupby(["dataset", "error_bound", "predictor"])["comp_ratio"].idxmax()]
print(f"BSC best entropy coder: {100 * (best['entropy_coder'] == 'bsc').mean():.1f}% "
      f"of {len(best)} (dataset, bound, predictor) combinations\n")

keys = ["dataset", "error_bound", "entropy_coder"]
wide = reset.pivot_table(index=keys + ["series_length", "n_series"], columns="reset_after_each",
                         values="comp_ratio").reset_index()
wide = wide.rename(columns={False: "nlms_concat", True: "nlms_reset"})
wide["gain"] = wide["nlms_concat"] / wide["nlms_reset"]  # > 1: concatenation better

quant = main[main["predictor"] == "quant"][keys + ["comp_ratio"]].rename(columns={"comp_ratio": "quant"})
merged = wide.merge(quant, on=keys)

print("Concatenated / reset NLMS (> 1: concatenation better)")
print(f"{'bound':>7s} {'coder':>7s} {'n':>4s} {'concat better':>13s} {'median gain':>11s} "
      f"{'within 5%':>9s} {'rho(gain, length)':>17s}")
for (error_bound, coder), group in wide.groupby(["error_bound", "entropy_coder"]):
    rho = group["gain"].rank().corr(group["series_length"].rank())
    print(f"{error_bound:7g} {coder:>7s} {len(group):4d} {(group['gain'] > 1).mean():13.0%} "
          f"{group['gain'].median():11.3f} {((group['gain'] - 1).abs() < 0.05).mean():9.0%} {rho:17.2f}")

print("\nDirect quantization vs. NLMS, same entropy coder (ratios use the 1D resp. 2D .npy size; headers differ by < 1 KB)")
print(f"{'bound':>7s} {'coder':>7s} {'n':>4s} {'vs concat':>9s} {'vs reset':>9s} {'vs better of both':>17s}")
for (error_bound, coder), group in merged.groupby(["error_bound", "entropy_coder"]):
    better_nlms = np.maximum(group["nlms_concat"], group["nlms_reset"])
    print(f"{error_bound:7g} {coder:>7s} {len(group):4d} {(group['quant'] > group['nlms_concat']).mean():9.0%} "
          f"{(group['quant'] > group['nlms_reset']).mean():9.0%} {(group['quant'] > better_nlms).mean():17.0%}")

# Warm-up share: with a reset, the first 33 values of every series are quantized directly
coarse = merged[(merged["error_bound"] == 0.1) & (merged["entropy_coder"] == "bsc")].copy()
coarse["warmup_share"] = np.minimum(33 / coarse["series_length"], 1.0)
print(f"\ndelta = 0.1, BSC: warm-up share of values (33 / series length): median {coarse['warmup_share'].median():.0%}, "
      f"max {coarse['warmup_share'].max():.0%}")
for label, subset in [("short series (< 300)", coarse[coarse["series_length"] < 300]),
                      ("long series (>= 300)", coarse[coarse["series_length"] >= 300])]:
    if len(subset):
        print(f"  {label:22s} n = {len(subset):3d}: concat better {(subset['gain'] > 1).mean():4.0%}, "
              f"median gain {subset['gain'].median():.3f}, quant beats reset NLMS {(subset['quant'] > subset['nlms_reset']).mean():4.0%}")