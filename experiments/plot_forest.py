"""Forest plot of AUROC (95% patient-bootstrap CI) for all methods, both cohorts,
on the seed-0 draw, from final_table.csv; written to results/forest_auroc.png, or to
$BTTR_FIGURES_DIR/forest_auroc.png when that variable is set."""
import warnings; warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from core import config


def build_figure(df, figsize=(9.6, 3.4), ytick_fs=8.5, title_fs=10):
    """Draw the forest plot from the final_table.csv frame and return the figure.

    The defaults reproduce forest_auroc.png; export_journal_figures.py passes the journal
    width and lettering sizes. Marks, colours, limits and strings do not depend on the arguments."""
    label = {"bttr": "BTTR", "hubert": "HuBERT-ECG probe",
             "cnn": "CNN", "clinical": "clinical features", "cp": "CP surrogate",
             "linear": "Ridge logistic (flattened beat)"}
    order = ["bttr", "hubert", "cnn", "clinical", "cp", "linear"]
    cohorts = [("AFIB (primary)", "AFIB (42 positives, 126 controls)"),
               ("AFIB+AFLT (secondary)", "AFIB or flutter (50 positives, 150 controls)")]
    colors = {"bttr": "#1b7837", "hubert": "#762a83", "cnn": "#9970ab", "clinical": "#d6604d", "cp": "#5aae61",
              "linear": "#2166ac"}
    missing = sorted(set(df.method) - set(order))
    if missing:
        raise ValueError(f"final_table.csv holds methods the forest plot does not draw: {missing}")
    # the x range covers every interval; 0.40 to 0.85 unless an interval reaches outside it
    x_lo = min(0.40, np.floor((df.ci_lo.min() - 0.01) * 20) / 20)
    x_hi = max(0.85, np.ceil((df.ci_hi.max() + 0.01) * 20) / 20)

    fig, axes = plt.subplots(1, 2, figsize=figsize, sharex=True)
    for ax, (key, title) in zip(axes, cohorts):
        d = df[df.cohort == key].set_index("method")
        ys = np.arange(len(order))[::-1]
        for y, m in zip(ys, order):
            mu, lo, hi = d.loc[m, "auroc"], d.loc[m, "ci_lo"], d.loc[m, "ci_hi"]
            lw = 2.6 if m == "bttr" else 2.0
            ax.plot([lo, hi], [y, y], color=colors[m], lw=lw, solid_capstyle="round")
            ax.plot(mu, y, "o", color=colors[m], ms=7 if m == "bttr" else 6)
        ax.axvline(0.5, ls=":", color="0.6", lw=1)
        ax.set_yticks(ys); ax.set_yticklabels([label[m] for m in order], fontsize=ytick_fs)
        ax.set_xlim(x_lo, x_hi); ax.set_title(title, fontsize=title_fs)
        ax.set_xlabel("AUROC (95% patient-bootstrap CI)")
    axes[1].tick_params(labelleft=False)
    fig.tight_layout()
    return fig


def main():
    """Write forest_auroc.png into $BTTR_FIGURES_DIR when it is set (paper.py --out-dir sets it), else into results/."""
    import os
    from pathlib import Path
    out_dir = Path(os.environ["BTTR_FIGURES_DIR"]) if os.environ.get("BTTR_FIGURES_DIR") else config.RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(config.RESULTS_DIR / "final_table.csv")
    fig = build_figure(df)
    fig.savefig(out_dir / "forest_auroc.png", dpi=200)
    print(f"wrote {out_dir / 'forest_auroc.png'} from final_table.csv")


if __name__ == "__main__":
    main()
