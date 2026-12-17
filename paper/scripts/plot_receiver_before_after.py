"""Figure (main text, Fig. 9): the loser's chirps do not change when the winner chases again.

A   the comparison, on a real excerpt (``EXCERPT``). Top: consecutive chases (indigo) and all loser chirps (teal)
    of one competition, the intervals between the chases numbered. Bottom: the same intervals aligned at the end
    of the chase before them. Thick lines are the waiting times compared for one chirp: from that chirp to the next
    chase (teal), and from the same time since the chase offset (open circle) in the intervals in which the winner
    had not chased again and the loser had not chirped yet (dark gray; up to their own first chirp, if any), as in
    ``stats_reattack_matched.py``. The intervals whose loser had already chirped (bottom rows) are not compared.
B   after the chirp: fraction of intervals without a new chase, against time since the loser's first chirp after
    the offset (teal) and since the matched moments (gray). Weighted Kaplan-Meier; bands 2.5-97.5 % of resamples
    of the competitions (bootstrap). Dotted: the matched curve raised to the power 0.5, i.e. what a chirp that
    halved the chase rate would give. Inset: posterior of the primary hazard model's hazard ratio.
C   before the chirp: interval from the previous chase's offset to this chase's onset, for chases with and without
    a loser chirp in the offset window (``loser_chirped_offset_window``), cumulative fraction on a log axis, medians
    as dots; within competitions: each competition's own curves averaged with the same weight in both groups,
    ``n_chirp * n_none / (n_chirp + n_none)`` (competitions without both groups carry none). Inset: posterior of
    the acausal control's hazard ratio (``placebo``: a loser chirp around the *next* offset, same adjustment as
    the primary model).

    paper/run.sh plot_receiver_before_after.py   # chain reattack, after stats_reattack_matched.py
"""

from __future__ import annotations

import json

import arviz as az
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter
from scipy.stats import gaussian_kde

import reattack_matched as rm
from manuscript_stats import write_stats
from offset_window import offset_window
from paper_config import FIGURES, OUT, PRIMARY_OUT, PROCESSED
from style import letter_subplots, loser_color, other_color, set_light_style

NAME = "plot_receiver_before_after"
OBS_DATA = (PROCESSED / "chirp_effect_on_dominant_adaptive_window" / "data"
            / "chirp_effect_on_dominant_obs.csv")
HAZARD_DIR = PROCESSED / "reattack_hazard"  # stats_reattack_hazard.py: intervals.csv, posteriors
MATCHED_DIR = PROCESSED / "reattack_matched"  # stats_reattack_matched.py: curves, summary, loser chirps
HAZARD_STATS = OUT / "stats" / "reattack_hazard.json"
PRIMARY_FIT, PRIMARY_COV = "primary", "chirped"  # B's inset
CONTROL_FIT, CONTROL_COV = "placebo", "next_chirped"  # C's inset (the acausal control)

PREDICTOR = "loser_chirped_offset_window"  # C: M2's predictor
PREV = "time_since_previous_chasing"  # previous chase's offset -> this chase's onset [s]
COMP = "recording"  # one competition (the models' grouping)

# Palette (Figs. 5-8): after a loser chirp in the loser teal, without in dark gray, chases in the chasing indigo.
CHIRP_C, NONE_C, CHASE_C = loser_color, "0.35", other_color
CTRL_C, BAND_GREY, MUTED = NONE_C, "grey", "#6e6e6e"
BAND_ALPHA = 0.35  # as Fig. 6's bands
CHASE_ALPHA = 0.55
CURVE_LW = 1.1
APPEASE_HR = 0.5  # B: the dotted reference, a chirp that halves the chase rate
APPEASE_LS = (0, (1.2, 1.2))
ANNOT_FS = "small"  # 6.7 pt at the 8-pt base

# A: nine consecutive intervals with typical loser chirping (28 chirps, most of them around a chase offset; chirps
# in 7 of 9 intervals), from the primary run. ``interval``: the one (counted from 1) whose first chirp is compared with matched moments.
EXCERPT = {"recording": "2020-05-19-10_00", "first_chase": 98, "n_intervals": 9, "interval": 5}
BAR_H = 0.52  # height of a chase bar (rows are 1 apart)
ROW_GAP = 0.6  # extra space between the groups of rows
ALIGNED_XLIM = (-8.0, 41.0)
SCALE_S = 30

# Layout [cm]. A over the full width (the excerpt above its aligned intervals); B and C below, the same size.
W_CM, H_CM = 17.4, 13.9
LEFT, FULL_W = 1.25, 15.95
STRIP_BOTTOM, STRIP_H = 12.65, 0.5
ROW1_BOTTOM, ROW1_H = 7.5, 4.3
ROW2_BOTTOM, ROW2_H = 1.15, 4.25
C_X, BC_W = 10.1, 7.1
LETTER_DX, LETTER_DY = 0.95, 0.45
INSET_XLIM = (0.75, 1.6)  # hazard ratios
XLIM_S = (1.0, 2000.0)  # C (seconds, log)
XTICKS_S = [1, 10, 100, 1000]


# ---------------------------------------------------------------------------
# data: C (chasing events)
# ---------------------------------------------------------------------------
def analysed_events(obs: pd.DataFrame) -> pd.DataFrame:
    """The chasing events with a previous interval (present and positive), with a boolean column ``chirp``
    (M2's predictor). The first chase of a recording has no previous interval."""
    required = [COMP, PREDICTOR, PREV]
    missing = [c for c in required if c not in obs.columns]
    if missing:
        raise KeyError(f"columns missing from the per-chase table: {missing}")
    keep = obs[PREV].notna() & (obs[PREV] > 0)
    ev = obs.loc[keep, required].copy()
    if ev[PREDICTOR].isna().any():
        raise ValueError(f"{PREDICTOR} has missing values")
    ev["chirp"] = ev[PREDICTOR].astype(bool)
    return ev


def group_counts(ev: pd.DataFrame) -> pd.DataFrame:
    """Chasing events per competition with (column True) and without (False) a loser chirp."""
    return ev.groupby([COMP, "chirp"]).size().unstack(fill_value=0).reindex(columns=[False, True], fill_value=0)


def competition_weights(ev: pd.DataFrame) -> pd.Series:
    """Each competition's weight, the same for both groups: ``n1 * n0 / (n1 + n0)`` (0 without both groups)."""
    n = group_counts(ev)
    n1, n0 = n[True].astype(float), n[False].astype(float)
    return (n1 * n0 / (n1 + n0)).where((n1 > 0) & (n0 > 0), 0.0)


def event_weights(ev: pd.DataFrame) -> pd.Series:
    """Per event: its competition's weight shared among the competition's events of its group, normalised so
    that the weights of each group sum to 1. The weighted cumulative fraction of a group is then the weighted
    average of the competitions' own cumulative fractions."""
    w_c = competition_weights(ev)
    if w_c.sum() <= 0:
        raise ValueError("no competition has chasing events with and without a loser chirp")
    n_cg = ev.groupby([COMP, "chirp"])[COMP].transform("size").astype(float)
    return ev[COMP].map(w_c).astype(float) / n_cg / w_c.sum()


def weighted_ecdf(x, w) -> tuple[np.ndarray, np.ndarray]:
    """Sorted values and the cumulative fraction (weights normalised to 1) at each of them."""
    x, w = np.asarray(x, float), np.asarray(w, float)
    order = np.argsort(x, kind="stable")
    x, w = x[order], w[order]
    keep = w > 0
    x, w = x[keep], w[keep]
    return x, np.cumsum(w) / w.sum()


def weighted_median(x, w) -> float:
    """The smallest value at which the weighted cumulative fraction reaches one half."""
    xs, F = weighted_ecdf(x, w)
    return float(xs[np.searchsorted(F, 0.5 - 1e-12)])


def competition_ratios(ev: pd.DataFrame, col: str = PREV) -> pd.Series:
    """Per competition with both groups: median interval with / without a loser chirp."""
    med = ev.groupby([COMP, "chirp"])[col].median().unstack()
    if True not in med.columns or False not in med.columns:
        return pd.Series(dtype=float)
    return (med[True] / med[False]).dropna()


def summarise_previous(ev: pd.DataFrame) -> dict:
    """Panel C's numbers (write_stats-ready)."""
    w = event_weights(ev)
    used = w > 0
    n = group_counts(ev[used])
    rel = ev[PREV] / ev.groupby(COMP)[PREV].transform("median")
    g = {"chirp": ev["chirp"] & used, "no_chirp": ~ev["chirp"] & used}
    curve = {k: weighted_median(ev.loc[m, PREV], w[m]) for k, m in g.items()}
    pooled = {k: float(ev.loc[m, PREV].median()) for k, m in g.items()}
    normed = {k: float(rel[m].median()) for k, m in g.items()}
    r = competition_ratios(ev[used])
    return {
        "n_events": {"chirp": int(n[True].sum()), "no_chirp": int(n[False].sum()), "total": int(used.sum())},
        "n_events_all_competitions": int(len(ev)),
        "n_competitions": int((competition_weights(ev) > 0).sum()),
        "n_competitions_all": int(ev[COMP].nunique()),
        # medians of the plotted (competition-averaged) curves
        "median_s": curve, "median_ratio": curve["chirp"] / curve["no_chirp"],
        # every event counted once (trial composition included)
        "pooled_median_s": pooled, "pooled_median_ratio": pooled["chirp"] / pooled["no_chirp"],
        # intervals divided by their competition's median interval
        "relative_median": normed, "relative_median_ratio": normed["chirp"] / normed["no_chirp"],
        "competitions": {"n": int(len(r)), "n_below_1": int((r < 1).sum()), "n_above_1": int((r > 1).sum()),
                         "median_ratio": float(r.median()), "min_ratio": float(r.min()),
                         "max_ratio": float(r.max())},
        "n_outside_axis": int(((ev.loc[used, PREV] < XLIM_S[0]) | (ev.loc[used, PREV] > XLIM_S[1])).sum()),
    }


# ---------------------------------------------------------------------------
# data: A (intervals, chirps), B (matched curves), the models' HRs
# ---------------------------------------------------------------------------
def primary_intervals(iv: pd.DataFrame) -> pd.DataFrame:
    """The primary hazard model's intervals (those with a previous interval), as the matched comparison."""
    for col in (COMP, "onset", "offset", "length", "event", "first_chirp", "prev_interval"):
        if col not in iv.columns:
            raise KeyError(f"column {col!r} missing from the interval table")
    return iv[iv["prev_interval"].notna()]


def loser_chirps(table: pd.DataFrame) -> dict[str, np.ndarray]:
    """recording -> sorted loser chirp times (``loser_chirps.csv`` of stats_reattack_matched)."""
    return {rec: np.sort(g["time_s"].to_numpy(float)) for rec, g in table.groupby(COMP)}


def load_matched(matched_dir=MATCHED_DIR) -> tuple[dict, dict]:
    """The curves (``curves.npz``) and numbers (``summary.json``) of stats_reattack_matched.py."""
    for f in ("curves.npz", "summary.json"):
        if not (matched_dir / f).exists():
            raise FileNotFoundError(f"{matched_dir / f} missing: run stats_reattack_matched.py (chain reattack)")
    with np.load(matched_dir / "curves.npz") as z:
        curves = {k: z[k] for k in z.files}
    return curves, json.loads((matched_dir / "summary.json").read_text())


def model_hr(path=HAZARD_STATS, fit: str = PRIMARY_FIT) -> dict:
    """The hazard ratio of a fit, as the text cites it (``write_stats("reattack_hazard")``)."""
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run stats_reattack_hazard.py (chain reattack)")
    fits = json.loads(path.read_text())["values"]["fits"]
    if fit not in fits:
        raise ValueError(f"no fit {fit!r} in {path}")
    hr = fits[fit]["hr"]
    return {"median": float(hr["median"]), "hdi": [float(x) for x in hr["hdi"]]}


def hr_draws(fit: str, covariate: str, hazard_dir=HAZARD_DIR) -> np.ndarray:
    """Posterior draws of a fit's hazard ratio, exp(slope of ``covariate``)."""
    path = hazard_dir / f"{fit}.nc"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run stats_reattack_hazard.py (chain reattack)")
    return np.exp(np.asarray(az.from_netcdf(path).posterior[covariate]).reshape(-1))


def primary_excerpt(primary_out=PRIMARY_OUT) -> tuple[pd.DataFrame, np.ndarray]:
    """A's excerpt and the loser chirps of its competition, from the primary run in every run: the excerpt is an
    illustration, and at another detection threshold its chirps may be missing."""
    processed = primary_out / "data" / "processed"
    iv = primary_intervals(pd.read_csv(processed / "reattack_hazard" / "intervals.csv"))
    chirps = loser_chirps(pd.read_csv(processed / "reattack_matched" / "loser_chirps.csv"))
    return excerpt(iv, **EXCERPT), chirps[EXCERPT["recording"]]


def excerpt(iv: pd.DataFrame, recording: str, first_chase: int, n_intervals: int, interval: int) -> pd.DataFrame:
    """``n_intervals`` consecutive intervals of a recording, one row each, with the next chase's offset
    (``next_offset``), the time since the offset at which the loser had chirped (``switch``, inf if never) and
    the row's role in the matched comparison for the first chirp of ``interval`` (counted from 1): ``chirp``,
    ``matched`` (at that time no new chase and no counted chirp yet) or ``other``."""
    g = iv[iv[COMP] == recording].set_index("chase").sort_index()
    want = range(first_chase, first_chase + n_intervals + 1)
    if not set(want) <= set(g.index):
        raise ValueError(f"{recording}: chases {want.start}-{want.stop - 1} are not all in the interval table")
    rows = g.loc[first_chase:first_chase + n_intervals - 1].copy()
    rows["next_offset"] = g.loc[first_chase + 1:first_chase + n_intervals, "offset"].to_numpy()
    rows["switch"] = rm.switch_times(rows.reset_index())
    s = float(rows["switch"].iloc[interval - 1])
    if not (np.isfinite(s) and s > 0):
        raise ValueError(f"interval {interval} has no first chirp after the offset")
    rows["role"] = np.where((rows["length"] > s) & (rows["switch"] > s), "matched", "other")
    rows.iloc[interval - 1, rows.columns.get_loc("role")] = "chirp"
    if not (rows["role"] == "matched").any():
        raise ValueError("no interval of the excerpt is matched to the chirp")
    return rows


def summarise_excerpt(rows: pd.DataFrame, chirps: np.ndarray) -> dict:
    """Panel A's numbers (write_stats-ready: numbers only; the recording is named in ``EXCERPT``)."""
    t0, t1 = float(rows["onset"].iloc[0]), float(rows["next_offset"].iloc[-1])
    k0 = int(np.flatnonzero(rows["role"] == "chirp")[0])
    return {"first_chase": int(rows.index[0]), "n_intervals": int(len(rows)), "interval": k0 + 1,
            "chirp_s": float(rows["switch"].iloc[k0]), "n_matched": int((rows["role"] == "matched").sum()),
            "n_chirped": int(np.isfinite(rows["switch"]).sum()),
            "n_chirps": int(((chirps >= t0) & (chirps <= t1)).sum()), "span_s": t1 - t0,
            "length_s": [float(x) for x in rows["length"]]}


# ---------------------------------------------------------------------------
# figure
# ---------------------------------------------------------------------------
def _rc_tweaks() -> None:  # as plot_chase_validation (the v2 figures' helpers)
    mpl.rcParams.update({"lines.markeredgewidth": 0.5, "xtick.major.size": 3, "ytick.major.size": 3,
                         "xtick.minor.size": 1.8, "ytick.minor.size": 1.8, "xtick.major.width": 0.8,
                         "ytick.major.width": 0.8, "axes.linewidth": 0.8, "legend.handlelength": 1.6,
                         "legend.fontsize": ANNOT_FS})


def _axes_cm(fig, x, y, w, h):
    W, H = fig.get_size_inches() * 2.54
    return fig.add_axes((x / W, y / H, w / W, h / H))


def _letters_cm(fig, axes_and_offsets):
    W, H = fig.get_size_inches() * 2.54
    axs, xo, yo, lets = [], [], [], []
    for ax, let, dx, dy in axes_and_offsets:
        bb = ax.get_position()
        axs.append(ax)
        lets.append(let)
        xo.append(-dx / (bb.width * W))
        yo.append(1 + dy / (bb.height * H))
    letter_subplots(axs, letters=lets, xoffset=xo, yoffset=yo)


def axes_extents(fig, named_axes) -> str:
    """Each axes' extent in figure cm (to check the alignment)."""
    W, H = fig.get_size_inches() * 2.54
    lines = [f"{'axes':<6}{'left':>7}{'right':>7}{'bottom':>8}{'top':>7}{'width':>7}{'height':>8}"
             f"  [cm; figure {W:.2f} x {H:.2f}]"]
    for name, ax in named_axes:
        bb = ax.get_position()
        lines.append(f"{name:<6}{bb.x0 * W:7.3f}{bb.x1 * W:7.3f}{bb.y0 * H:8.3f}{bb.y1 * H:7.3f}"
                     f"{bb.width * W:7.3f}{bb.height * H:8.3f}")
    return "\n".join(lines)


def _plain(v, _pos=None) -> str:
    return f"{v:g}"


def _log_time_axis(ax) -> None:
    ax.set_xscale("log")
    ax.set_xlim(*XLIM_S)
    ax.xaxis.set_major_locator(FixedLocator(XTICKS_S))
    ax.xaxis.set_major_formatter(FuncFormatter(_plain))
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
    ax.xaxis.set_minor_formatter(NullFormatter())


def _chase_bar(ax, start, end, y, h=BAR_H) -> None:
    ax.fill_between([start, end], y - h / 2, y + h / 2, color=CHASE_C, alpha=CHASE_ALPHA, lw=0, zorder=2)


def _chirp_ticks(ax, t, y, h) -> None:
    ax.vlines(t, y - h / 2, y + h / 2, color=CHIRP_C, lw=0.9, zorder=5)


def excerpt_panel(ax, rows: pd.DataFrame, chirps: np.ndarray) -> None:
    """A, top: the excerpt as it happened, its intervals numbered."""
    t0, t1 = float(rows["onset"].iloc[0]), float(rows["next_offset"].iloc[-1])
    for start, end in [(t0, rows["offset"].iloc[0]), *zip(rows["end"], rows["next_offset"])]:
        _chase_bar(ax, start - t0, end - t0, 0, 1.0)
    _chirp_ticks(ax, chirps[(chirps >= t0) & (chirps <= t1)] - t0, 0, 1.0)
    for k, (off, end) in enumerate(zip(rows["offset"], rows["end"]), 1):
        ax.text((off + end) / 2 - t0, -0.62, str(k), ha="center", va="top", fontsize=ANNOT_FS, color=MUTED)
    first = float(rows.loc[rows["role"] == "chirp", "first_chirp"].iloc[0])
    ax.text(0, 0.62, "chase", color=CHASE_C, fontsize=ANNOT_FS, ha="left", va="bottom")
    ax.text(first - t0, 0.62, "loser chirps", color=CHIRP_C, fontsize=ANNOT_FS, ha="center", va="bottom")
    ax.plot([t1 - t0 - SCALE_S, t1 - t0], [0.85, 0.85], color="k", lw=1.0, solid_capstyle="butt", clip_on=False)
    ax.text(t1 - t0 - SCALE_S / 2, 1.0, f"{SCALE_S} s", ha="center", va="bottom", fontsize=ANNOT_FS)
    ax.set_xlim(0, t1 - t0)
    ax.set_ylim(-0.5, 0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    sns.despine(ax=ax, left=True, bottom=True)


def aligned_panel(ax, rows: pd.DataFrame, chirps: np.ndarray) -> None:
    """A, bottom: the excerpt's intervals aligned at the chase offset: the one with the chirp, the matched ones,
    the others. Thick lines: the waiting times that are compared."""
    s = float(rows.loc[rows["role"] == "chirp", "switch"].iloc[0])
    numbered = rows.assign(number=np.arange(1, len(rows) + 1))
    y, y_first, y_last = 0.0, {}, {}
    for role in ("chirp", "matched", "other"):
        for _, r in numbered[numbered["role"] == role].iterrows():
            off, L = float(r["offset"]), float(r["length"])
            _chase_bar(ax, max(r["onset"] - off, ALIGNED_XLIM[0]), 0, y)
            _chase_bar(ax, L, min(r["next_offset"] - off, ALIGNED_XLIM[1]), y)
            ax.plot([0, L], [y, y], color="0.7", lw=0.8, zorder=1, solid_capstyle="butt")
            if role == "chirp":
                ax.plot([s, L], [y, y], color=CHIRP_C, lw=2.2, zorder=3, solid_capstyle="butt")
                x_mid = (s + L) / 2
            elif role == "matched":
                ax.plot([s, min(L, r["switch"])], [y, y], color=NONE_C, lw=2.2, zorder=3, solid_capstyle="butt")
                ax.plot([s], [y], "o", ms=3.4, mfc="w", mec=NONE_C, mew=0.9, zorder=6)
            c = chirps[(chirps >= r["onset"]) & (chirps <= r["next_offset"])] - off
            _chirp_ticks(ax, c[(c >= ALIGNED_XLIM[0]) & (c <= ALIGNED_XLIM[1])], y, BAR_H + 0.2)
            ax.text(ALIGNED_XLIM[0] - 0.6, y, str(r["number"]), ha="right", va="center", fontsize=ANNOT_FS,
                    color=MUTED)
            y_first.setdefault(role, (y, min(r["next_offset"] - off, ALIGNED_XLIM[1])))
            y_last[role] = y
            y += 1
        y += ROW_GAP
    ax.plot([s, s], [0.45, y_last["matched"] - 0.2], color=CHIRP_C, lw=0.6, ls="--", zorder=1)
    ax.text(x_mid, -0.4, "time to next chase", color=CHIRP_C, fontsize=ANNOT_FS, ha="center", va="bottom")
    for role, words, color in (("matched", "same moment, no chirp yet", NONE_C), ("other", "already chirped", MUTED)):
        if role in y_first:
            ax.text(y_first[role][1] + 0.8, y_first[role][0], words, color=color, fontsize=ANNOT_FS, ha="left",
                    va="center")
    ax.set_xlim(*ALIGNED_XLIM)
    ax.set_ylim(y - 1 - ROW_GAP + 0.5, -0.5)
    ax.set_yticks([])
    ax.set_xticks([0, 10, 20, 30, 40])
    ax.set_xlabel("Time since chase offset [s]")
    sns.despine(ax=ax, left=True, offset=3)


def ratio_inset(ax, rect, draws: np.ndarray) -> dict:
    """Posterior of a hazard ratio (density, median, 95 % HDI), as the insets of Fig. 8."""
    ins = ax.inset_axes(rect)
    x = np.linspace(*INSET_XLIM, 500)
    dens = gaussian_kde(draws, bw_method=0.25)(x)
    ins.fill_between(x, 0, 0.75 * dens / dens.max(), color=CHIRP_C, alpha=BAND_ALPHA, lw=0, zorder=2)
    lo, hi = (float(v) for v in az.hdi(draws, hdi_prob=0.95))
    med = float(np.median(draws))
    ins.plot([lo, hi], [-0.18, -0.18], color="k", lw=0.8, solid_capstyle="round")
    ins.scatter([med], [-0.18], s=9, marker="o", edgecolor="k", facecolor="w", lw=0.8, zorder=10)
    ins.axvline(1, color="grey", lw=0.5, ls="--", zorder=1)
    ins.text(1, 1, f"{med:.2f} [{lo:.2f}, {hi:.2f}]", transform=ins.transAxes, ha="right", va="bottom",
             fontsize=ANNOT_FS)
    ins.set_xlim(*INSET_XLIM)
    ins.set_ylim(-0.42, 0.85)
    ins.set_yticks([])
    ins.set_xticks([1.0, 1.5])
    ins.tick_params(axis="x", length=2, width=0.5, labelsize=ANNOT_FS, pad=1.5)
    ins.set_xlabel("chase rate, chirp / no chirp", fontsize=ANNOT_FS, labelpad=2)
    ins.patch.set_alpha(0)
    sns.despine(ax=ins, left=True)
    return {"median": med, "hdi": [lo, hi]}


def survival_panel(ax, curves: dict, design: str = "first_chirp", appease: bool = True) -> None:
    """Weighted Kaplan-Meier "not yet re-attacked" after the trigger (teal) and matched moments (gray)."""
    t = curves["grid"]
    for g, line_c, band_c in ((rm.CONTROL, CTRL_C, BAND_GREY), (rm.TRIGGER, CHIRP_C, CHIRP_C)):
        k = f"{design}_survival_{g}"
        ax.fill_between(t, curves[k + "_lo"], curves[k + "_hi"], color=band_c, alpha=BAND_ALPHA, lw=0, zorder=1,
                        step="post")
        ax.step(t, curves[k], where="post", color=line_c, lw=1.0, zorder=3 if g == rm.TRIGGER else 2)
    if appease:
        ax.plot(t, curves[f"{design}_survival_{rm.CONTROL}"] ** APPEASE_HR, color=CHIRP_C, lw=0.8, ls=APPEASE_LS,
                zorder=2.5)
    ax.axvline(0, c="k", lw=0.5, ls="--")
    ax.set_xlim(0, float(t[-1]))
    ax.set_xticks(np.arange(0, float(t[-1]) + 0.1, 10))
    ax.set_ylim(0, 1.02)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_yticklabels(["0", "", "0.5", "", "1"])
    ax.set_ylabel("Not yet re-attacked")


def survival_labels(ax, curves: dict, design: str = "first_chirp") -> None:
    """B's curves named at their ends."""
    t = curves["grid"]
    at = lambda k, u: float(curves[f"{design}_survival_{k}"][np.searchsorted(t, u)])
    ax.text(t[-1], at(rm.CONTROL, 15) ** APPEASE_HR + 0.02, "if chirps halved the chase rate", color=CHIRP_C,
            fontsize=ANNOT_FS, ha="right", va="bottom")
    ax.text(t[-1], at(f"{rm.CONTROL}_hi", 26), "no chirp", color=CTRL_C, fontsize=ANNOT_FS, ha="right", va="bottom")
    ax.text(t[-1], at(f"{rm.TRIGGER}_lo", 30) - 0.02, "chirp", color=CHIRP_C, fontsize=ANNOT_FS, ha="right", va="top")


def matched_legend(ax, summary: dict, design: str, trigger_label: str, loc: str = "lower left",
                   appease: bool = True) -> None:
    """Legend of a matched comparison, with the numbers of triggers and matched moments."""
    d = summary[design]
    handles = matched_handles(appease)
    labels = [f"{trigger_label} ($n$ = {d['n_triggers']:,})",
              f"matched moments, no chirp yet ($n$ = {d['n_matched_moments']:,})",
              f"if a chirp halved the re-attack rate (HR {APPEASE_HR:g})"][:len(handles)]
    ax.legend(handles, labels, loc=loc, frameon=False, fontsize=ANNOT_FS, borderaxespad=0.2, handlelength=1.5,
              handletextpad=0.5, labelspacing=0.35)


def matched_handles(appease: bool = True) -> list:
    """Legend symbols of a matched comparison: trigger (teal band and line), matched (gray), HR 0.5 (dotted)."""
    handles = [(Patch(color=CHIRP_C, alpha=BAND_ALPHA, lw=0), Line2D([], [], color=CHIRP_C, lw=1.0)),
               (Patch(color=BAND_GREY, alpha=BAND_ALPHA, lw=0), Line2D([], [], color=CTRL_C, lw=1.0))]
    if appease:
        handles.append(Line2D([], [], color=CHIRP_C, lw=0.8, ls=APPEASE_LS))
    return handles


def interval_panel(ax, ev: pd.DataFrame, w: pd.Series) -> dict:
    """C: competition-averaged cumulative fractions of the previous interval for both groups; medians as dots."""
    medians = {}
    for chirp, color in ((False, NONE_C), (True, CHIRP_C)):
        m = (ev["chirp"] == chirp) & (w > 0)
        xs, F = weighted_ecdf(ev.loc[m, PREV], w[m])
        # steps from 0 at the axis' left edge to 1 at its right edge
        ax.step(np.r_[XLIM_S[0], xs, XLIM_S[1]], np.r_[0, F, 1], where="post", color=color, lw=CURVE_LW,
                zorder=3 if chirp else 2, solid_joinstyle="miter")
        med = weighted_median(ev.loc[m, PREV], w[m])
        ax.plot([med], [0.5], "o", ms=3.6, mfc=color, mec="white", mew=0.6, zorder=4)
        medians[chirp] = med
    _log_time_axis(ax)
    ax.set_ylim(0, 1.02)  # as B; the line at 1 not cut by the axes' top
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_yticklabels(["0", "", "0.5", "", "1"])
    ax.annotate(f"chirp, {medians[True]:.0f} s", (medians[True], 0.5), xytext=(-5, 1), textcoords="offset points",
                ha="right", va="center", fontsize=ANNOT_FS, color=CHIRP_C)
    ax.annotate(f"no chirp, {medians[False]:.0f} s", (medians[False], 0.5), xytext=(5, -2), textcoords="offset points",
                ha="left", va="center", fontsize=ANNOT_FS, color=NONE_C)
    ax.set_xlabel("Previous inter-chase interval [s]")
    ax.set_ylabel("Cumulative fraction")
    return medians


def draw(rows, chirps, curves, draws, ev):
    set_light_style()
    _rc_tweaks()
    fig = plt.figure(figsize=(W_CM / 2.54, H_CM / 2.54))
    ax_a = _axes_cm(fig, LEFT, STRIP_BOTTOM, FULL_W, STRIP_H)
    ax_a2 = _axes_cm(fig, LEFT, ROW1_BOTTOM, FULL_W, ROW1_H)
    ax_b = _axes_cm(fig, LEFT, ROW2_BOTTOM, BC_W, ROW2_H)
    ax_c = _axes_cm(fig, C_X, ROW2_BOTTOM, BC_W, ROW2_H)
    excerpt_panel(ax_a, rows, chirps)
    aligned_panel(ax_a2, rows, chirps)

    survival_panel(ax_b, curves)
    survival_labels(ax_b, curves)
    ax_b.set_xlabel("Time since chirp or matched moment [s]")
    ax_b.set_ylabel("Not yet chased again")
    interval_panel(ax_c, ev, event_weights(ev))
    shown = {"after": ratio_inset(ax_b, (0.05, 0.2, 0.46, 0.19), draws["after"]),
             "before": ratio_inset(ax_c, (0.54, 0.2, 0.46, 0.19), draws["before"])}
    for ax, title in ((ax_b, "After the chirp"), (ax_c, "Before the chirp")):
        sns.despine(ax=ax, offset=4, trim=False)
        ax.set_title(title, loc="center", pad=7)
    _letters_cm(fig, [(ax_a, "A", LETTER_DX, 0.4), (ax_b, "B", LETTER_DX, LETTER_DY),
                      (ax_c, "C", LETTER_DX, LETTER_DY)])
    return fig, {"A": ax_a, "A2": ax_a2, "B": ax_b, "C": ax_c}, shown


def main() -> None:
    window = offset_window()
    curves, summary = load_matched()
    if summary["window_s"] != list(window):
        raise ValueError(f"reattack_matched was computed with the window {summary['window_s']}, not {window}")
    iv = primary_intervals(pd.read_csv(HAZARD_DIR / "intervals.csv"))
    if len(iv) != summary["n_intervals"]:
        raise ValueError(f"{len(iv)} intervals vs {summary['n_intervals']} in reattack_matched (rerun it)")
    rows, rec_chirps = primary_excerpt()
    ev = analysed_events(pd.read_csv(OBS_DATA))
    draws = {"after": hr_draws(PRIMARY_FIT, PRIMARY_COV), "before": hr_draws(CONTROL_FIT, CONTROL_COV)}

    fig, axes, shown = draw(rows, rec_chirps, curves, draws, ev)
    for key, fit in (("after", PRIMARY_FIT), ("before", CONTROL_FIT)):  # the insets show the numbers the text cites
        cited = model_hr(fit=fit)
        if not np.allclose([shown[key]["median"], *shown[key]["hdi"]], [cited["median"], *cited["hdi"]]):
            raise ValueError(f"{fit}: the posterior gives {shown[key]}, reattack_hazard.json {cited}")
    print(axes_extents(fig, list(axes.items())))
    FIGURES.mkdir(parents=True, exist_ok=True)
    paths = [FIGURES / f"{NAME}.{ext}" for ext in ("pdf", "png")]
    for p in paths:
        fig.savefig(p, dpi=300)
    plt.close(fig)
    stats = {"window_s": list(window), "previous": summarise_previous(ev),
             "excerpt": summarise_excerpt(rows, rec_chirps),
             "hr_shown": shown}
    print(json.dumps(stats, indent=1))
    print("\n".join(map(str, paths)))
    write_stats("receiver_before_after", stats)


if __name__ == "__main__":
    main()
