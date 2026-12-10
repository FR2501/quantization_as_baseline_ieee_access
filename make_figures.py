"""
All figures of the paper that are generated from data, from the CSVs in results/.
Figure files are named after their number in the camera-ready version (fig02_... to fig16_...).
Fig. 1 is a hand-drawn diagram and not generated here.

Figures whose CSV is missing are skipped with a message, so this can run after any subset
of the experiments. Fig. 7 also needs the normalized datasets.

Usage:  python make_figures.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
import seaborn as sns

import config
from qbaseline import data
from qbaseline.synthetic import example_series

# ---------------------------------------------------------------------------
# Shared constants (as in the original plot.py)
# ---------------------------------------------------------------------------

CODER_ORDER = ["huffman", "gzip", "zstd", "bsc"]
PRED_ORDER  = ["quant", "lorenzo", "nlms-32"]

PRED_COLORS = {"quant": "steelblue", "lorenzo": "darkorange", "nlms-32": "green"}
PRED_LABELS = {"quant": "Quant",     "lorenzo": "Lorenzo",    "nlms-32": "NLMS"}

CODER_COLORS = {"huffman": "tab:purple", "gzip": "tab:brown", "zstd": "tab:olive", "bsc": "tab:cyan"}
CODER_LABELS = {"huffman": "Huffman (Python)", "gzip": "gzip", "zstd": "zstd", "bsc": "BSC"}


def use_paper_theme():
    """The theme plot.py set on import; used for all figures except 12-14."""
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.5, palette=sns.color_palette("colorblind"))


def use_plain_matplotlib():
    """Figs. 12-14 came from scripts that did not import plot.py, i.e. without the seaborn theme."""
    sns.reset_orig()


def figure_path(file_name):
    os.makedirs(config.FIGURES_DIR, exist_ok=True)
    return os.path.join(config.FIGURES_DIR, file_name)


def load_csv(file_name):
    path = os.path.join(config.RESULTS_DIR, file_name)
    if not os.path.exists(path):
        print(f"skipping figures from {file_name}: {path} not found")
        return None
    return pd.read_csv(path)


# ---------------------------------------------------------------------------
# Section V-B and V-C: main experiments (results/main.csv)
# ---------------------------------------------------------------------------

def comp_rate_boxplot(result_df):
    df_plot = result_df[(result_df['error_bound'] == 1e-1) & (result_df['dataset'].str.startswith('ucr_tsca'))]

    g = sns.catplot(
        data=df_plot,
        x="compressor_short",
        y="comp_ratio",
        col="entropy_coder",
        col_order=CODER_ORDER,
        order=PRED_ORDER,
        kind="box",
        col_wrap=4,
        height=5,
        aspect=1.1,
        linewidth=1,
        fliersize=5,
        sharex=True,
        hue='compressor_short',
        palette=PRED_COLORS,
    )
    g.set_titles("{col_name}")

    for ax in g.axes.flat:
        ax.set_xlabel("")

    g.figure.subplots_adjust(right=0.85, wspace=0.25, hspace=0.3)
    plt.yscale("log")

    plt.tight_layout()
    plt.savefig(figure_path("fig02_comp_ratio_by_coder.pdf"))
    plt.close("all")


def byte_entropy(result_df):
    df_bsc = result_df[(result_df["entropy_coder"] == "bsc") & (result_df['dataset'].str.startswith('ucr_tsca'))]

    g = sns.FacetGrid(
        df_bsc,
        col="compressor_short",
        col_order=PRED_ORDER,
        hue="compressor_short",
        palette=PRED_COLORS,
        height=4,
        aspect=1,
        row_order=PRED_ORDER,
    )

    g.map_dataframe(
        sns.scatterplot,
        x="entropy_b",
        y="comp_ratio",
        s=35,
    )

    g.set_axis_labels("", "Compression Ratio")
    g.set_titles("{col_name}")

    g.figure.supxlabel("Byte-wise entropy")

    plt.yscale("log")

    plt.tight_layout()
    plt.savefig(figure_path("fig03_byte_entropy.pdf"))
    plt.close("all")


def int_entropy(result_df):
    df_bsc = result_df[(result_df["entropy_coder"] == "bsc") & (result_df['dataset'].str.startswith('ucr_tsca'))]

    g = sns.FacetGrid(
        df_bsc,
        col="compressor_short",
        col_order=PRED_ORDER,
        hue="compressor_short",
        palette=PRED_COLORS,
        height=4,
        aspect=1,
        row_order=PRED_ORDER,
    )

    g.map_dataframe(
        sns.scatterplot,
        x="int_entropy",
        y="comp_ratio",
        s=35,
    )

    g.set_axis_labels("", "Compression Ratio")
    g.set_titles("{col_name}")

    g.figure.supxlabel("Integer-wise entropy")

    plt.yscale("log")

    plt.tight_layout()
    plt.savefig(figure_path("fig04_int_entropy.pdf"))
    plt.close("all")


def plot_entropy_vs_compression(df, error_bound=0.1, entropy_coder='bsc'):
    subset = df[
        (df['error_bound'] == error_bound) &
        (df['entropy_coder'] == entropy_coder) &
        (df['dataset'].str.startswith('ucr_tsca'))
    ].copy()

    entropy_cols = {
        'entropy_b':   'Byte-wise entropy',
        'cont_entr_1': 'Contextual entropy (k=1)',
        'cont_entr_2': 'Contextual entropy (k=2)',
        'cont_entr_4': 'Contextual entropy (k=4)',
    }

    # Melt to long form so FacetGrid can facet on both compressor and entropy type
    long = subset.melt(
        id_vars=['dataset', 'compressor_short', 'comp_ratio'],
        value_vars=list(entropy_cols.keys()),
        var_name='entropy_col',
        value_name='entropy_val',
    )
    long['entropy_label'] = long['entropy_col'].map(entropy_cols)
    long['compressor_short'] = pd.Categorical(long['compressor_short'], categories=PRED_ORDER, ordered=True)
    long['entropy_label'] = pd.Categorical(long['entropy_label'], categories=list(entropy_cols.values()), ordered=True)

    g = sns.FacetGrid(
        long,
        row='compressor_short',
        col='entropy_label',
        row_order=PRED_ORDER,
        col_order=list(entropy_cols.values()),
        sharey=True,
        sharex='col',
        height=2.5,
        aspect=1.1,
    )

    def draw_scatter(data, **kwargs):
        ax = plt.gca()
        comp = data['compressor_short'].iloc[0]
        ax.scatter(
            data['entropy_val'],
            data['comp_ratio'],
            alpha=0.6,
            s=20,
            color=PRED_COLORS[comp],
        )
        ax.set_yscale('log')

        x = data['entropy_val'].values
        y = np.log10(data['comp_ratio'].values)
        mask = np.isfinite(x) & np.isfinite(y)
        if mask.sum() > 2:
            r2 = np.corrcoef(x[mask], y[mask])[0, 1] ** 2
            ax.text(0.95, 0.95, f'R²={r2:.2f}',
                    transform=ax.transAxes,
                    ha='right', va='top', fontsize=9,
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))

    g.map_dataframe(draw_scatter)

    g.set_titles(row_template='', col_template='{col_name}', size=10)
    g.set_axis_labels('Entropy (bits)', '')

    # Row labels (compressor name + y-axis label) on the leftmost axes
    for ax, comp in zip(g.axes[:, 0], PRED_ORDER):
        ax.set_ylabel(f'{PRED_LABELS[comp]}\nCompression Ratio', fontsize=9)

    g.figure.suptitle(
        f'Compression ratio vs. entropy measures ($\\delta$={error_bound}, {entropy_coder.upper()})',
        fontsize=12, y=1.02,
    )
    plt.tight_layout()
    g.figure.savefig(
        figure_path("fig05_context_entropy.pdf"),
        bbox_inches='tight',
    )
    plt.close("all")


def plot_error_bound_dependency(df, entropy_coder='bsc'):
    subset = df[(df['entropy_coder'] == entropy_coder) & (df['dataset'].str.startswith('ucr_tsca'))].copy()
    
    error_bounds = [1e-5, 1e-3, 1e-1]
    compressors = PRED_ORDER

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)

    for col, eb in enumerate(error_bounds):
        ax = axes[col]
        eb_data = subset[subset['error_bound'] == eb]

        plot_data   = [eb_data[eb_data['compressor_short'] == c]['comp_ratio'].dropna().values for c in compressors]
        plot_colors = [PRED_COLORS[c] for c in compressors]
        plot_labels = [PRED_LABELS[c] for c in compressors]
        
        bp = ax.boxplot(
            plot_data,
            patch_artist=True,
            medianprops=dict(color='black', linewidth=1.5),
            flierprops=dict(marker='o', markersize=3, alpha=0.5),
            widths=0.5
        )
        
        for patch, color in zip(bp['boxes'], plot_colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        
        for flier, color in zip(bp['fliers'], plot_colors):
            flier.set_markerfacecolor(color)
            flier.set_markeredgecolor(color)
        
        ax.set_yscale('log')
        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels(plot_labels)
        ax.set_title(f'$\\delta$ = {eb:.0e}', fontsize=11)
        
        if col == 0:
            ax.set_ylabel('Compression Ratio', fontsize=10)
        
    
    fig.suptitle(
        f'Compression ratio by error bound (BSC)',
        fontsize=12
    )
    plt.tight_layout()
    plt.savefig(figure_path("fig06_comp_ratio_by_error_bound.pdf"), bbox_inches='tight')
    plt.close("all")


# ---------------------------------------------------------------------------
# Section V-D and V-F: example series and synthetic datasets
# ---------------------------------------------------------------------------

def plot_dataset_examples():
    datasets = {
        'SmallKitchenAppliances\n(quantization wins)': 
            data.dataset_path('normalized', 'ucr_tsca/SmallKitchenAppliances.npy'),
        'StarLightCurves\n(prediction wins)': 
            data.dataset_path('normalized', 'ucr_tsca/StarLightCurves.npy'),
    }
    
    fig, axes = plt.subplots(2, 1, figsize=(5, 5), sharex=False)
    colors = ['steelblue', 'darkorange']
    
    for ax, (title, path), color in zip(axes, datasets.items(), colors):
        values = np.load(path)
        # Values 4320-5039: series 7 of SmallKitchenAppliances (length 720),
        # part of series 5 of StarLightCurves (length 1024)
        i = 6
        series = values[i*720:(i+1)*720]
        
        ax.plot(series, linewidth=0.8, color=color)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel('Value (z-normalized)')
        ax.grid(alpha=0.3)
    
    axes[-1].set_xlabel('Time step')
    
    plt.tight_layout()
    plt.savefig(figure_path("fig07_dataset_examples.pdf"), bbox_inches='tight')
    plt.close("all")


def plot_synthetic():
    examples = example_series()

    fig, axes = plt.subplots(2, 2, figsize=(10, 5), sharex=True)
    for ax, (title, data) in zip(axes.flatten(), examples.items()):
        ax.plot(data, linewidth=0.8, color='steelblue')
        ax.set_title(title, fontsize=10)
        ax.set_xlabel('Time step')
        ax.set_ylabel('Value')
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(figure_path("fig10_synthetic_examples.pdf"), bbox_inches='tight')
    plt.close("all")


def plot_synthetic_4panel(result_df, entropy_coder='bsc', noise_level=0.0):
    subset = result_df[(result_df['entropy_coder'] == entropy_coder) & (result_df['dataset'].str.startswith('synthetic'))].copy()
    
    error_bounds = [1e-5, 1e-3, 1e-1]
    eb_colors    = {1e-5: 'maroon', 1e-3: 'crimson', 1e-1: 'lightsalmon'}
    linestyles   = {'lorenzo': '-',  'nlms-32': '--'}
    markers      = {'lorenzo': 'o',  'nlms-32': 's'}
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    panels = [
        {
            'ax': axes[0, 0],
            'filter': f'step.*noise{noise_level}',
            'param_regex': r'dwell(\d+)',
            'param_col': 'dwell',
            'xlabel': 'Mean dwell time (samples)',
            'title': 'Step functions',
            'xscale': 'log2',
        },
        {
            'ax': axes[0, 1],
            'filter': f'linear.*noise{noise_level}',
            'param_regex': r'seg(\d+)',
            'param_col': 'seg',
            'xlabel': 'Mean segment length (samples)',
            'title': 'Piecewise linear',
            'xscale': 'log2',
        },
        {
            'ax': axes[1, 0],
            'filter': f'sine.*noise{noise_level}',
            'param_regex': r'freq(\d+\.?\d*)',
            'param_col': 'freq',
            'xlabel': 'Frequency',
            'title': 'Sinusoidal',
            'xscale': 'log10',
        },
        {
            'ax': axes[1, 1],
            'filter': f'ar.*noise{noise_level}',
            'param_regex': r'coef(\d+\.?\d*)',
            'param_col': 'coef',
            'xlabel': 'AR coefficient',
            'title': 'AR process',
            'xscale': 'linear',
        },
    ]
    
    for panel in panels:
        ax = panel['ax']
        data = subset[
            subset['dataset'].str.contains(panel['filter'], regex=True)
        ].copy()
        
        data['param'] = data['dataset'].str.extract(
            panel['param_regex']
        ).astype(float)
        
        quant = data[data['compressor_short'] == 'quant']
        
        for comp in ['lorenzo', 'nlms-32']:
            comp_data = data[data['compressor_short'] == comp]
            merged = quant.merge(
                comp_data[['dataset', 'error_bound', 'comp_ratio', 'param']],
                on=['dataset', 'error_bound', 'param'],
                suffixes=('_quant', '_comp')
            )
            merged['ratio_factor'] = (
                merged['comp_ratio_quant'] / merged['comp_ratio_comp']
            )
            for eb in error_bounds:
                eb_data = merged[
                    merged['error_bound'] == eb
                ].groupby('param')['ratio_factor'].median()
                ax.plot(
                    eb_data.index, eb_data.values,
                    linestyle=linestyles[comp],
                    color=eb_colors[eb],
                    marker=markers[comp],
                    markersize=5,
                    label=f'{comp} $\\delta$={eb:.0e}'
                )
        
        ax.axhline(
            y=1.0, color='black', linestyle=':',
            linewidth=1.5, label='break-even'
        )
        
        if panel['xscale'] == 'log2':
            ax.set_xscale('log', base=2)
        elif panel['xscale'] == 'log10':
            ax.set_xscale('log', base=10)
        
        ax.set_xlabel(panel['xlabel'], fontsize=11)
        ax.set_ylabel('Compression ratio factor\n(quant / competitor)', fontsize=10)
        ax.set_title(panel['title'], fontsize=12)
        ax.legend(fontsize=9, ncol=2)
        ax.grid(alpha=0.3)
    
    fig.suptitle(
        f'Synthetic dataset analysis (BSC, noise σ={noise_level})',
        fontsize=13
    )
    plt.tight_layout()
    plt.savefig(figure_path("fig11_synthetic_analysis.pdf"), bbox_inches='tight')
    plt.close("all")


# ---------------------------------------------------------------------------
# Section V-E: rate-distortion curves (results/rd.csv)
# ---------------------------------------------------------------------------

def plot_rd_curves_for_dataset(df, dataset, file_name, entropy_coder='bsc'):
    """
    One PDF per dataset with two panels, one line per predictor. Points along a
    line are the error bounds of the sweep, connected in order of the error bound.
        left:  PSNR vs. bitrate
        right: compression ratio vs. RMSE (log-log)
    """
    dataset_data = df[(df['entropy_coder'] == entropy_coder) & (df['dataset'] == dataset)]
    if dataset_data.empty:
        return

    fig, (ax_psnr, ax_cr) = plt.subplots(1, 2, figsize=(9, 3.5))

    for pred in PRED_ORDER:
        pred_data = dataset_data[dataset_data['compressor_short'] == pred].sort_values('error_bound')
        if pred_data.empty:
            continue

        ax_psnr.plot(
            pred_data['bits_per_value'], pred_data['psnr'],
            marker='o', markersize=4, linewidth=1.2,
            color=PRED_COLORS[pred], label=PRED_LABELS[pred],
        )
        ax_cr.plot(
            pred_data['rmse'], pred_data['comp_ratio'],
            marker='o', markersize=4, linewidth=1.2,
            color=PRED_COLORS[pred], label=PRED_LABELS[pred],
        )

    ax_psnr.set_xlabel('Bitrate (bits/value)')
    ax_psnr.set_ylabel('PSNR (dB)')
    ax_psnr.grid(alpha=0.3)

    ax_cr.set_xscale('log')
    ax_cr.set_yscale('log')
    ax_cr.set_xlabel('RMSE')
    ax_cr.set_ylabel('Compression Ratio')
    ax_cr.grid(alpha=0.3)

    dataset_name = dataset.split('/')[-1].removesuffix('.npy')

    handles, labels = ax_psnr.get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=len(PRED_ORDER), bbox_to_anchor=(0.5, 1.08))
    fig.suptitle(f'{dataset_name} ({entropy_coder.upper()})', fontsize=11, y=1.14)

    plt.tight_layout()
    plt.savefig(figure_path(file_name), bbox_inches='tight')
    plt.close(fig)


# ---------------------------------------------------------------------------
# Section V-G: SZ3 (results/sz3.csv)
# ---------------------------------------------------------------------------

def readable_log_ticks(axis):
    """Plain-number ticks on a log axis that spans less than a decade (default ticks overlap there)."""
    axis.set_major_locator(ticker.MaxNLocator(nbins=5))
    axis.set_major_formatter(ticker.FormatStrFormatter("%.3g"))
    axis.set_minor_locator(ticker.NullLocator())


def plot_gains(result_df, comparisons, path):
    """One panel per comparison: distribution of the ratio quotient per bound, win rate under each bound."""
    order = sorted(result_df["error_bound"].unique())
    # squeeze=False: with a single comparison, plt.subplots would otherwise return a bare Axes
    fig, axes = plt.subplots(1, len(comparisons), figsize=(5 * len(comparisons), 3.6), sharey=True, squeeze=False)

    for ax, (column, _, _, label, meaning) in zip(axes[0], comparisons):
        sns.stripplot(data=result_df, x="error_bound", y=column, order=order, size=3, alpha=0.6, jitter=0.25, ax=ax)
        sns.boxplot(data=result_df, x="error_bound", y=column, order=order, showfliers=False,
                    boxprops={"facecolor": "none"}, width=0.5, ax=ax)

        ax.set_yscale("log")
        ax.axhline(1.0, color="grey", linewidth=0.8, linestyle="--", zorder=0)
        readable_log_ticks(ax.yaxis)

        tick_labels = []
        for error_bound in order:
            gains = result_df.loc[result_df["error_bound"] == error_bound, column]
            tick_labels.append(f"$\\delta$ = {error_bound:g}\n{(gains > 1.0).mean():.0%}")
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(tick_labels)

        ax.set_title(label)
        ax.set_xlabel(f"% under each bound: {meaning}", fontsize=9)
        ax.set_ylabel("ratio quant / ratio SZ3")

    fig.tight_layout()
    fig.savefig(figure_path(path), bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Appendix A: concatenation vs. reset (results/concat_vs_reset.csv)
# ---------------------------------------------------------------------------

def pair_variants(result_df):
    """One row per (dataset, coder, bound) with both variants side by side."""
    keys = ["dataset", "entropy_coder", "error_bound", "n_series", "series_length"]

    wide = result_df.pivot_table(index=keys, columns="reset_after_each", values="comp_ratio").reset_index()
    wide = wide.rename(columns={True: "ratio_reset", False: "ratio_concat"})

    n_before = len(wide)
    wide = wide.dropna(subset=["ratio_reset", "ratio_concat"])
    if len(wide) < n_before:
        print(f"warning: dropped {n_before - len(wide)} configurations missing one of the two variants")

    # > 1 means concatenation compresses better
    wide["gain"] = wide["ratio_concat"] / wide["ratio_reset"]
    return wide


def plot_gain_distribution(wide, path):
    """Paired gain per coder and bound; share of datasets where concatenation wins on top."""
    # sharex=False: with shared x axes, set_xticklabels on one panel replaces the labels on all
    # of them, so every panel would show the win rates of the last one.
    grid = sns.FacetGrid(wide, col="error_bound", height=3.4, aspect=1.1, sharex=False, sharey=True)
    grid.map_dataframe(sns.stripplot, x="entropy_coder", y="gain", order=CODER_ORDER,
                       size=3, alpha=0.6, jitter=0.25)
    grid.map_dataframe(sns.boxplot, x="entropy_coder", y="gain", order=CODER_ORDER,
                       showfliers=False, boxprops={"facecolor": "none"}, width=0.5)

    for error_bound, ax in zip(grid.col_names, grid.axes.flat):
        ax.set_yscale("log")
        ax.axhline(1.0, color="grey", linewidth=0.8, linestyle="--", zorder=0)

        readable_log_ticks(ax.yaxis)

        # Win rate (share of datasets where concatenation compresses better) under each coder name
        subset = wide[wide["error_bound"] == error_bound]
        tick_labels = []
        for coder in CODER_ORDER:
            gains = subset.loc[subset["entropy_coder"] == coder, "gain"]
            tick_labels.append(f"{coder}\n{(gains > 1.0).mean():.0%}" if len(gains) > 0 else coder)
        ax.set_xticks(range(len(CODER_ORDER)))
        ax.set_xticklabels(tick_labels)

    grid.set_axis_labels("", "ratio concatenated / ratio reset")
    grid.figure.supxlabel("% under each coder: share of datasets where concatenation compresses better",
                          y=-0.04, fontsize=10)
    grid.set_titles(col_template="δ = {col_name}")
    grid.figure.savefig(figure_path(path), bbox_inches="tight")
    plt.close(grid.figure)


def plot_gain_vs_series_length(wide, path):
    """Gain against series length: the warm-up cost of a reset should matter less for long series."""
    grid = sns.FacetGrid(wide, row="error_bound", col="entropy_coder", col_order=CODER_ORDER,
                         height=2.6, aspect=1.1, margin_titles=True)
    grid.map_dataframe(sns.scatterplot, x="series_length", y="gain", s=14, alpha=0.7, linewidth=0)

    for ax in grid.axes.flat:
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.axhline(1.0, color="grey", linewidth=0.8, linestyle="--", zorder=0)
        readable_log_ticks(ax.yaxis)

    grid.set_axis_labels("series length", "ratio concatenated / ratio reset")
    grid.set_titles(row_template="δ = {row_name}", col_template="{col_name}")
    grid.figure.savefig(figure_path(path), bbox_inches="tight")
    plt.close(grid.figure)


# ---------------------------------------------------------------------------
# Appendix B: runtime and memory (results/resources_*.csv)
# ---------------------------------------------------------------------------

def plot_end_to_end_breakdown(stage_df, dataset, error_bound, filename=None):
    """
    Stacked horizontal bars, one per predictor x entropy coder: median wall time of
    predict + encode (compression, left) and decode + reconstruct (decompression, right).
    Prediction stages in the predictor's color, entropy coding in the coder's color.
    The label at the end of each bar is the entropy coder's share of the total.
    Note: predictors and the Huffman coder are Python, gzip/zstd/BSC are C binaries.
    """
    subset = stage_df[(stage_df['dataset'] == dataset) & (stage_df['error_bound'] == error_bound)]
    coders = [coder for coder in CODER_ORDER if coder in subset['entropy_coder'].unique()]

    fig, axes = plt.subplots(1, 2, figsize=(12, 0.35 * len(PRED_ORDER) * len(coders) + 1.5), sharey=True)
    directions = [('Compression', 'predict', 'encode'), ('Decompression', 'reconstruct', 'decode')]

    for ax, (title, predictor_stage, coder_stage) in zip(axes, directions):
        bar_labels = []
        position = 0
        for pred in PRED_ORDER:
            for coder in coders:
                predictor_rows = subset[(subset['predictor'] == pred) & (subset['stage'] == predictor_stage)]
                coder_rows = subset[(subset['predictor'] == pred) & (subset['entropy_coder'] == coder) &
                                    (subset['stage'] == coder_stage)]
                if predictor_rows.empty or coder_rows.empty:
                    continue

                predictor_s = predictor_rows['wall_s'].iloc[0]
                coder_s = coder_rows['wall_s'].iloc[0]

                ax.barh(position, predictor_s, color=PRED_COLORS[pred], edgecolor='white')
                ax.barh(position, coder_s, left=predictor_s, color=CODER_COLORS[coder], edgecolor='white')
                ax.text(predictor_s + coder_s, position, f' {100 * coder_s / (predictor_s + coder_s):.0f}%',
                        va='center', fontsize=8)

                bar_labels.append(f'{PRED_LABELS[pred]} + {CODER_LABELS[coder]}')
                position += 1

        ax.set_yticks(range(len(bar_labels)))
        ax.set_yticklabels(bar_labels, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel('Wall time (s, median)')
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3, axis='x')
        ax.margins(x=0.12)

    dataset_name = dataset.split('/')[-1].removesuffix('.npy')
    n_values = subset['n_values'].iloc[0]
    fig.suptitle(f'{dataset_name} ({n_values:,} values), $\\delta$ = {error_bound:g}', fontsize=11)

    plt.tight_layout()
    plt.savefig(figure_path(filename), bbox_inches='tight')
    plt.close(fig)


def plot_entropy_coder_resources(raw_df, stage_df, predictor='quant', filename=None):
    """
    Entropy coders only, for the deltas of one predictor. One row per dataset; columns:
    encode throughput, decode throughput, encode peak memory, decode peak memory,
    each over the error bound, one line per coder.
    Throughput is MB of original float32 data per second: median over the repeats,
    whiskers from the fastest to the slowest repeat. Memory comes from one run per stage:
    filled markers = peak RSS of the coder binary (GNU time), hollow markers = peak of
    Python-level allocations (tracemalloc, Huffman only); the two are not the same quantity.
    """
    datasets = sorted(stage_df['dataset'].unique(),
                      key=lambda d: stage_df[stage_df['dataset'] == d]['n_values'].iloc[0])
    coders = [coder for coder in CODER_ORDER if coder in stage_df['entropy_coder'].unique()]
    error_bounds_with_data = sorted(stage_df[stage_df['predictor'] == predictor]['error_bound'].unique())

    fig, axes = plt.subplots(len(datasets), 4, figsize=(15, 2.8 * len(datasets)), squeeze=False)

    for row, dataset in enumerate(datasets):
        for coder in coders:
            for col, stage in enumerate(['encode', 'decode']):
                stage_rows = stage_df[(stage_df['dataset'] == dataset) & (stage_df['predictor'] == predictor) &
                                      (stage_df['entropy_coder'] == coder) &
                                      (stage_df['stage'] == stage)].sort_values('error_bound')
                if stage_rows.empty:
                    continue

                # Throughput with min/max whiskers over the repeats. Median, slowest and fastest
                # all come from the raw repeats, so they are computed identically; the clipping
                # guards against rounding differences when the median repeat is also an extreme
                # (always the case for REPEATS = 1).
                repeats = raw_df[(raw_df['dataset'] == dataset) & (raw_df['predictor'] == predictor) &
                                 (raw_df['entropy_coder'] == coder) & (raw_df['stage'] == stage)]
                repeat_throughput = repeats['original_bytes'] / 1e6 / repeats['wall_s']
                by_error_bound = repeat_throughput.groupby(repeats['error_bound'])
                error_bounds = stage_rows['error_bound']
                median = by_error_bound.median().loc[error_bounds].values
                slowest = by_error_bound.min().loc[error_bounds].values
                fastest = by_error_bound.max().loc[error_bounds].values

                ax = axes[row, col]
                ax.errorbar(error_bounds, median,
                            yerr=[np.maximum(median - slowest, 0), np.maximum(fastest - median, 0)],
                            marker='o', markersize=4, linewidth=1.2, capsize=2,
                            color=CODER_COLORS[coder], label=CODER_LABELS[coder])

                # Peak memory
                ax = axes[row, col + 2]
                is_tracemalloc = (stage_rows['memory_method'] == 'tracemalloc_peak').all()
                ax.plot(stage_rows['error_bound'], stage_rows['peak_memory_bytes'] / 1e6,
                        marker='o', markersize=5, linewidth=1.2, color=CODER_COLORS[coder],
                        markerfacecolor='none' if is_tracemalloc else CODER_COLORS[coder],
                        label=CODER_LABELS[coder])

        dataset_name = dataset.split('/')[-1].removesuffix('.npy')
        n_values = stage_df[stage_df['dataset'] == dataset]['n_values'].iloc[0]
        titles = ['Encode throughput', 'Decode throughput', 'Encode peak memory', 'Decode peak memory']
        ylabels = ['MB/s', 'MB/s', 'MB', 'MB']
        for col in range(4):
            ax = axes[row, col]
            ax.set_xscale('log')
            ax.set_xticks(error_bounds_with_data)
            ax.set_xticklabels([f'{error_bound:g}' for error_bound in error_bounds_with_data])
            ax.xaxis.set_minor_locator(ticker.NullLocator())
            ax.set_yscale('log')
            ax.grid(alpha=0.3)
            ax.set_ylabel(ylabels[col] if col > 0 else f'{dataset_name}\n({n_values:,} values)\n{ylabels[col]}')
            if row == 0:
                ax.set_title(titles[col], fontsize=10)
            if row == len(datasets) - 1:
                ax.set_xlabel('Error bound $\\delta$')

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=len(coders), bbox_to_anchor=(0.5, 1.02))
    fig.suptitle(f'Entropy coders on {PRED_LABELS[predictor]} deltas', y=1.05)

    plt.tight_layout()
    plt.savefig(figure_path(filename), bbox_inches='tight')
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    use_paper_theme()

    main_df = load_csv("main.csv")
    if main_df is not None:
        main_df["compressor_short"] = main_df["predictor"]
        main_df["entropy_b"] = main_df["entropy"]
        comp_rate_boxplot(main_df)                    # Fig. 2
        byte_entropy(main_df)                         # Fig. 3
        int_entropy(main_df)                          # Fig. 4
        plot_entropy_vs_compression(main_df)          # Fig. 5
        plot_error_bound_dependency(main_df)          # Fig. 6
        plot_synthetic_4panel(main_df, noise_level=0.1)  # Fig. 11

    if os.path.isdir(data.collection_dir("normalized", "ucr_tsca")):
        plot_dataset_examples()                       # Fig. 7
    else:
        print("skipping Fig. 7: normalized UCR-TSCA datasets not found")

    plot_synthetic()                                  # Fig. 10

    rd_df = load_csv("rd.csv")
    if rd_df is not None:
        rd_df["compressor_short"] = rd_df["predictor"]
        plot_rd_curves_for_dataset(rd_df, "ucr_tsca/ACSF1.npy", "fig08_rd_ACSF1.pdf")                       # Fig. 8
        plot_rd_curves_for_dataset(rd_df, "ucr_tsca/StarLightCurves.npy", "fig09_rd_StarLightCurves.pdf")   # Fig. 9

    use_plain_matplotlib()

    sz3_df = load_csv("sz3.csv")
    if sz3_df is not None:
        plt.rcParams["pdf.fonttype"] = 42
        sz3_df["gain"] = sz3_df["ratio_quant_bsc"] / sz3_df["ratio_sz3"]
        comparison = ("gain", "ratio_quant_bsc", "ratio_sz3", "quant + BSC / SZ3", "quant + BSC better")
        plot_gains(sz3_df, [comparison], "fig12_sz3.pdf")                                                    # Fig. 12
        plt.rcParams["pdf.fonttype"] = 3

    reset_df = load_csv("concat_vs_reset.csv")
    if reset_df is not None:
        wide = pair_variants(reset_df)
        plot_gain_distribution(wide, "fig13_concat_vs_reset.pdf")                                            # Fig. 13
        plot_gain_vs_series_length(wide, "fig14_concat_vs_reset_by_length.pdf")                              # Fig. 14

    use_paper_theme()

    raw_df = load_csv("resources_raw.csv")
    stage_df = load_csv("resources_per_stage.csv")
    if raw_df is not None and stage_df is not None:
        plot_end_to_end_breakdown(stage_df, "ucr_tsca/StarLightCurves.npy", 0.1, filename="fig15_runtime_breakdown.pdf")   # Fig. 15
        plot_entropy_coder_resources(raw_df, stage_df, predictor="quant", filename="fig16_entropy_coder_resources.pdf")    # Fig. 16

    print(f"figures written to {config.FIGURES_DIR}")


if __name__ == "__main__":
    main()
