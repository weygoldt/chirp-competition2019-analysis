"""Alternative layout of plot_receiver_before_after.py (draft, 2026-12-17): the posteriors as panel D.

    PYTHONPATH=paper/scripts PAPER_OUT=<primary run> PAPER_FIGURE_DIR=<dir> python draft_reattack_figure.py
"""
import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import gaussian_kde

import plot_receiver_before_after as f
from paper_config import FIGURES

f.set_light_style()
f._rc_tweaks()
curves, _ = f.load_matched()
iv = f.primary_intervals(pd.read_csv(f.HAZARD_DIR / "intervals.csv"))
chirps = f.loser_chirps(pd.read_csv(f.MATCHED_DIR / "loser_chirps.csv"))
rows, k0, s = f.excerpt(iv, **f.EXCERPT)
ev = f.analysed_events(pd.read_csv(f.OBS_DATA))
fig = plt.figure(figsize=(f.W_CM / 2.54, f.H_CM / 2.54))
cm = lambda x, y, w, h: f._axes_cm(fig, x, y, w, h)
a, a2 = cm(f.LEFT, f.STRIP_BOTTOM, f.FULL_W, f.STRIP_H), cm(f.LEFT, f.ROW1_BOTTOM, f.FULL_W, f.ROW1_H)
b, c, d = (cm(x, f.ROW2_BOTTOM, w, f.ROW2_H) for x, w in ((1.25, 5.0), (7.9, 4.6), (13.5, 3.7)))
f.excerpt_panel(a, rows, chirps[f.EXCERPT["recording"]])
f.aligned_panel(a2, rows, k0, s)
f.survival_panel(b, curves)
f.survival_labels(b, curves)
b.texts[0].set_y(0.915)  # clear of the dotted line in the narrower panel
b.set_xlabel("Time since chirp [s]")
b.set_ylabel("Not yet chased again")
f.interval_panel(c, ev, f.event_weights(ev))
c.set_xlabel("Previous interval [s]")
for ax, t in ((b, "After the chirp"), (c, "Before the chirp")):
    sns.despine(ax=ax, offset=4)
    ax.set_title(t, loc="center", pad=7)
lim = (0.7, 1.6)
x = np.linspace(*lim, 500)
for y, fit, cov, lab in ((1.1, f.PRIMARY_FIT, f.PRIMARY_COV, "after"), (0, f.CONTROL_FIT, f.CONTROL_COV, "before")):
    draws = f.hr_draws(fit, cov)
    k = gaussian_kde(draws, bw_method=0.25)(x)
    d.fill_between(x, y, y + 0.6 * k / k.max(), color=f.CHIRP_C, alpha=f.BAND_ALPHA, lw=0)
    lo, hi = az.hdi(draws, hdi_prob=0.95)
    d.plot([lo, hi], [y - 0.13] * 2, color="k", lw=0.8)
    d.scatter([np.median(draws)], [y - 0.13], s=9, ec="k", fc="w", lw=0.8, zorder=10)
    d.text(lim[0], y + 0.05, lab, fontsize=f.ANNOT_FS, ha="left", va="bottom")
    d.text(lim[1], y - 0.2, f"{np.median(draws):.2f} [{lo:.2f}, {hi:.2f}]", fontsize=f.ANNOT_FS, ha="right", va="top")
d.axvline(1, color="grey", lw=0.5, ls="--", zorder=0)
d.set(xlim=lim, ylim=(-0.5, 1.85), yticks=[], xticks=[1, 1.5], xlabel="Chase rate, chirp / no chirp")
sns.despine(ax=d, left=True, offset=4)
f._letters_cm(fig, [(a, "A", 0.95, 0.4), (b, "B", 0.95, 0.45), (c, "C", 0.95, 0.45), (d, "D", 0.35, 0.45)])
for e in ("pdf", "png"):
    fig.savefig(FIGURES / f"variant_2.{e}", dpi=300)
