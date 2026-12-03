"""Timed cache comparison: no cache, exact text cache, FEC, exact cache + FEC, on the same seeds.

An exact (structural) cache is timed next to FEC. Four methods run
interleaved on the same machine, code and seeds, under their own setup (never over a stored run):
  baseline   no cache                                         mode baseline   tag baseline
  exact      exact cache keyed on the program text           mode exact      tag exact
  fec        FEC (fingerprint cache), as in the paper         mode fec        tag fec_<sampler>_frac<f>
  exact_fec  exact cache first, FEC on an exact miss          mode exact_fec  tag exact_fec_<sampler>_frac<f>
Setup 'cache_compare' (headline timing, no phase clock) or 'cache_compare_phase' (per-phase clock, same seeds);
with parameter overrides '<setup>_<hash>'.

Twin check: an exact cache only returns the value of the same program, so an exact run must evolve exactly like
the stored baseline of its seed; exact_fec returns, for a repeated text, the value FEC itself would return, so it
must evolve exactly like the stored FEC run. baseline and fec runs must reproduce their stored twins as well.
Compared: best program (final and after each generation), number of evaluations, min/avg/max fitness per
generation. A run that fails is renamed .mismatch.

Commands:
  python cache_compare.py check [GE|GP]      twin-check every cache-comparison run on this machine
  python cache_compare.py summary [GE|GP]    per dataset and method: medians over seeds, paired speedups
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import datasets

ROOT = datasets.ROOT
SETUP = "cache_compare"
PHASE_SETUP = "cache_compare_phase"
METHODS = ("baseline", "exact", "fec", "exact_fec")
TWIN_FIELDS = ("best_phenotype", "best_phenotype_per_generation", "n_train_evals", "best_train_error",
               "best_test_error")
TWIN_GEN_FIELDS = ("min", "avg", "max", "invalid")


def setup(overrides: dict | None, phase_timing: bool) -> str:
    import ge
    base = PHASE_SETUP if phase_timing else SETUP
    return base if not overrides else f"{base}_{ge.setup_id(overrides)}"


def twin_path(path: Path, record: dict) -> Path:
    """The stored run this run must reproduce: same algorithm, dataset and seed under the setup without the comparison
    prefix; an exact run's twin is the baseline, an exact_fec run's twin the FEC run of the same sampler/fraction."""
    s = record["setup"]
    base = PHASE_SETUP if s.startswith(PHASE_SETUP) else SETUP
    twin_setup = "default" if s == base else s[len(base) + 1:]
    f = record.get("fec") or {}
    mode = record["mode"]
    tag = "baseline" if mode in ("baseline", "exact") else f"fec_{f['sampler']}_frac{float(f['fraction']):g}"
    return ROOT / "results" / record["algorithm"].lower() / twin_setup / record["dataset"] / tag / f"seed{record['seed']}.json"


def compare(a: dict, b: dict) -> list[str]:
    """Fields in which two runs' evolution differs (empty: identical)."""
    bad = [k for k in TWIN_FIELDS if k in b and a.get(k) != b.get(k)]
    if a["measures"]["n_evals"] != b["measures"]["n_evals"]:
        bad.append("measures.n_evals")
    ga, gb = a.get("generations", []), b.get("generations", [])
    if len(ga) != len(gb):
        bad.append("generations.length")
    else:
        bad += sorted({f"generations.{k}" for x, y in zip(ga, gb) for k in TWIN_GEN_FIELDS
                       if not _same(x.get(k), y.get(k))})
    return bad


def _same(x, y) -> bool:
    if isinstance(x, float) and isinstance(y, float) and np.isnan(x) and np.isnan(y):
        return True
    return x == y


def check_twin(path: Path) -> dict:
    """Compare a cache-comparison run with its stored twin, write the outcome into the run record; a mismatch renames the file
    to .mismatch. Returns {"path", "twin", "ok", "mismatches"}."""
    path = Path(path)
    record = json.loads(path.read_text())
    tp = twin_path(path, record)
    shown = str(tp.relative_to(ROOT)) if tp.is_relative_to(ROOT) else str(tp)
    bad = compare(record, json.loads(tp.read_text())) if tp.is_file() else ["twin missing"]
    record["twin"] = {"twin": shown, "ok": not bad, "mismatches": bad}
    path.write_text(json.dumps(record, indent=1) + "\n")
    if bad:
        path.rename(path.with_suffix(".mismatch"))
    return {"path": str(path), **record["twin"]}


# ---------------------------------------------------------------- table

def load_runs(algorithm: str | None = None, root: Path = ROOT) -> list[Path]:
    algos = [algorithm.lower()] if algorithm else ["ge", "gp"]
    return sorted(p for a in algos for p in (root / "results" / a).glob(f"{SETUP}*/*/*/seed*.json"))   # both setups


def run_row(r: dict) -> dict:
    """One run: identity, times, counts and (phase-timed runs) every phase."""
    f, m = r.get("fec") or {}, r["measures"]
    hits = f.get("hits", 0) if r["mode"] in ("fec", "exact_fec") else 0
    row = {"algorithm": r["algorithm"], "dataset": r["dataset"], "setup": r["setup"], "method": r["mode"],
           "seed": r["seed"], "n_train": r["n_train"], "wall_time_sec": r["wall_time_sec"],
           "generation_time_sec": r["generation_time_sec"], "eval_time_sec": m["eval_time_sec"],
           "sampling_time_sec": f.get("sampling_time_sec", 0.0), "n_evals": m["n_evals"],
           "n_full_evals": m["n_full_evals"], "n_fingerprint_evals": m["n_sample_evals"],
           "exact_hits": f.get("exact_hits", 0), "fec_hits": hits,
           "exact_cache_size": f.get("exact_cache_size", 0), "fec_cache_size": f.get("cache_size", 0),
           "peak_rss_bytes": r.get("peak_rss_bytes"), "test_accuracy": 1 - r["best_test_error"],
           "twin_ok": (r.get("twin") or {}).get("ok"), "code_commit": r.get("code_commit"),
           "avg_operators": float(np.mean([g["avg_operators"] for g in r["generations"]])),   # program size
           "avg_used_codons": float(np.mean([g.get("avg_used_codons", np.nan) for g in r["generations"]]))}
    row.update(r.get("phases") or {})
    return row


STORE_TABLE = ROOT / "results" / "store" / "cache_compare.csv.gz"   # one row per run, for use without the run files


def table(algorithm: str | None = None) -> pd.DataFrame:
    """One row per run, from the run files; without run files, from the stored table of the same rows."""
    paths = load_runs(algorithm)
    if paths or not STORE_TABLE.is_file():
        return pd.DataFrame([run_row(json.loads(p.read_text())) for p in paths])
    df = pd.read_csv(STORE_TABLE, float_precision="round_trip", low_memory=False)
    return df[df.algorithm == algorithm.upper()].reset_index(drop=True) if algorithm else df


def paired_ratios(df: pd.DataFrame, column: str, reference: str) -> pd.DataFrame:
    """Per (algorithm, dataset, setup, method, seed): reference method's value / this method's value (> 1: faster)."""
    key = ["algorithm", "dataset", "setup", "seed"]
    ref = df[df.method == reference].set_index(key)[column]
    out = df.set_index(key)[[column, "method"]].join(ref.rename("ref"), how="inner")
    out["ratio"] = out["ref"] / out[column]
    return out.reset_index()


def summary(algorithm: str | None = None) -> pd.DataFrame:
    """Per (algorithm, dataset, setup, method): medians over seeds and paired median speedups vs baseline and exact."""
    df = table(algorithm)
    if df.empty:
        raise datasets.DatasetError("cache_compare", "no cache-comparison runs on this machine")
    key = ["algorithm", "dataset", "setup", "method"]
    med = df.groupby(key).agg(n=("seed", "size"), n_train=("n_train", "first"),
                              wall_s=("wall_time_sec", "median"), eval_s=("eval_time_sec", "median"),
                              full_evals=("n_full_evals", "median"), exact_hits=("exact_hits", "median"),
                              fec_hits=("fec_hits", "median"), twin_ok=("twin_ok", "all"))
    for col, short in (("wall_time_sec", "wall"), ("eval_time_sec", "eval")):
        for ref in ("baseline", "exact"):
            r = paired_ratios(df, col, ref).groupby(key)["ratio"].median()
            med[f"S_{short}_vs_{ref}"] = r
    return med.reset_index()


PAIRS = (("exact", "baseline"), ("fec", "baseline"), ("exact_fec", "baseline"), ("fec", "exact"),
         ("exact_fec", "exact"), ("exact_fec", "fec"))


def stats(df: pd.DataFrame, column: str = "wall_time_sec", n_boot: int = 2000) -> pd.DataFrame:
    """Per (algorithm, dataset, comparison m/ref): median over seeds of the paired ratio ref time / m time (> 1: m
    faster), 95 % bootstrap interval of that median (seeded), IQR, Wilcoxon signed-rank p on the log ratios and its
    Holm adjustment over the datasets of one algorithm and comparison."""
    from scipy.stats import wilcoxon
    from analysis import holm
    rng = np.random.default_rng(0)
    rows = []
    for (algo, name), d in df.groupby(["algorithm", "dataset"]):
        by = {m: g.set_index("seed")[column] for m, g in d.groupby("method")}
        for m, ref in PAIRS:
            if m not in by or ref not in by:
                continue
            r = (by[ref] / by[m]).dropna().to_numpy()
            boot = [np.median(rng.choice(r, len(r))) for _ in range(n_boot)]
            rows.append({"algorithm": algo, "dataset": name, "method": m, "ref": ref, "n": len(r),
                         "median": float(np.median(r)), "lo": float(np.percentile(boot, 2.5)),
                         "hi": float(np.percentile(boot, 97.5)),
                         "iqr": float(np.subtract(*np.percentile(r, [75, 25]))),
                         "p": float(wilcoxon(np.log(r)).pvalue) if len(r) >= 6 and np.any(r != 1) else float("nan")})
    out = pd.DataFrame(rows)
    out["p_holm"] = out.groupby(["algorithm", "method", "ref"])["p"].transform(lambda p: holm(p.to_numpy()))
    return out


def hit_shares(df: pd.DataFrame) -> pd.DataFrame:
    """Per (algorithm, dataset), over the exact_fec runs (they evolve exactly like FEC): exact repeats and
    fingerprint-only hits as shares of all evaluator calls (their sum is FEC's hit rate), and the share of FEC's hits
    that are exact repeats."""
    d = df[df.method == "exact_fec"].groupby(["algorithm", "dataset"])[["exact_hits", "fec_hits", "n_evals"]].sum()
    return pd.DataFrame({"repeat": d.exact_hits / d.n_evals, "fingerprint_only": d.fec_hits / d.n_evals,
                         "repeat_of_hits": d.exact_hits / (d.exact_hits + d.fec_hits)}).reset_index()


FIG_METHODS = (("exact", "exact cache", "o"), ("fec", "FEC 5%", "s"), ("exact_fec", "exact cache + FEC 5%", "^"))


SHORT = {"wine_quality": "wine", "electricity": "electr.", "covertype": "covert.", "dry_bean": "dry\nbean",
         "sleep": "sleep", "accelerometer": "accel."}


def figure(path: Path, column: str = "wall_time_sec", datasets: list[str] | None = None,
           algorithms: tuple = ("GE", "GP")) -> Path:
    """Four rows per algorithm (columns), datasets binary then multiclass by rows: (a) speedup of each cache over no
    cache; (b) speedup of FEC 5 % over the exact cache; markers are medians of per-seed ratios, whiskers 95 %
    intervals, hollow = not significant after Holm; (c) FEC's hits split into exact repeats and fingerprint-only hits,
    as shares of evaluations; (d) mean program size in operators along the baseline's path (exact-cache runs)."""
    import figstyle as fs
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    df = table()
    df = df[df.setup == SETUP]
    if datasets:
        df = df[df.dataset.isin(datasets)]
    corpus = datasets_info(df.dataset.unique())
    order = sorted(corpus, key=lambda n: (corpus[n]["n_classes"] > 2, corpus[n]["n_rows"]))
    st, hs = stats(df, column), hit_shares(df).set_index(["algorithm", "dataset"])
    algos = [a for a in algorithms if a in set(df.algorithm)]
    colour = {"exact": fs.BLUE, "fec": fs.ORANGE, "exact_fec": fs.GREEN}
    small = fs.BASE_SIZE - 1.5
    fs.use()
    fig, axes = plt.subplots(4, len(algos), figsize=(fs.TEXT_WIDTH, 7.0), sharex=True, squeeze=False,
                             gridspec_kw={"height_ratios": [1.3, 0.85, 1.0, 0.6]})
    size = df[df.method == "exact"].groupby(["algorithm", "dataset"]).avg_operators.mean()   # = baseline's path
    x = np.arange(len(order))
    split = sum(corpus[n]["n_classes"] <= 2 for n in order) - 0.5
    base = st[st.ref == "baseline"]
    lim_a = (min(0.8, base.lo.min() * 0.95), max(base.hi.max(), 1.2) * 1.05)
    vx = st[(st.method == "fec") & (st.ref == "exact")]
    lim_b = (min(0.6, vx.lo.min() * 0.8), max(vx.hi.max(), 1.25) * 1.15)

    def point(ax, xi, r, c, marker):
        ax.plot([xi, xi], [r.lo, r.hi], color=c, lw=1.1, zorder=2, solid_capstyle="round")
        ax.plot(xi, r["median"], marker=marker, ms=5, color=c, mec=c, mew=1.1,
                mfc=c if r.p_holm < 0.05 else "white", zorder=3, ls="none")

    for j, algo in enumerate(algos):
        ax, vx_ax, bx, cx = axes[:, j]
        s = st[st.algorithm == algo].set_index(["dataset", "method", "ref"])
        for k, (m, _label, marker) in enumerate(FIG_METHODS):          # (a) each cache vs no cache
            for i, name in enumerate(order):
                if (name, m, "baseline") in s.index:
                    point(ax, i + (k - 1) * 0.24, s.loc[(name, m, "baseline")], colour[m], marker)
        ax.set_ylim(*lim_a)
        for i, name in enumerate(order):                                  # (b) FEC 5 % vs exact cache
            if (name, "fec", "exact") in s.index:
                point(vx_ax, i, s.loc[(name, "fec", "exact")], colour["fec"], "s")
        vx_ax.set_ylim(*lim_b)
        vx_ax.text(0.01, 0.97, "\u2191 FEC 5% faster", transform=vx_ax.transAxes, ha="left", va="top",
                   fontsize=small, color=fs.INK_SECONDARY)
        vx_ax.text(0.99, 0.03, "\u2193 exact cache faster", transform=vx_ax.transAxes, ha="right", va="bottom",
                   fontsize=small, color=fs.INK_SECONDARY)
        for a_ in (ax, vx_ax):
            a_.axhline(1, color=fs.INK_SECONDARY, lw=0.7, ls=(0, (3, 2)), zorder=1)
        h = hs.loc[algo].reindex(order)                                   # (c) where FEC's hits came from
        bx.bar(x, h["repeat"], width=0.6, color=fs.BLUE, edgecolor="white", linewidth=1.0, zorder=2)
        bx.bar(x, h.fingerprint_only, bottom=h["repeat"], width=0.6, color=fs.ORANGE, edgecolor="white",
               linewidth=1.0, zorder=2)
        for i, (rep, fp, share) in enumerate(zip(h["repeat"], h.fingerprint_only, h.repeat_of_hits)):
            bx.text(i, rep + fp + 0.02, f"{100 * share:.0f}%", ha="center", va="bottom", fontsize=small,
                    color=fs.INK_SECONDARY)
        bx.set_ylim(0, 1)
        z = size.loc[algo].reindex(order)                                 # (d) program size
        cx.bar(x, z, width=0.6, color=fs.INK_SECONDARY, edgecolor="white", linewidth=1.0, zorder=2)
        for i, v in enumerate(z):
            cx.text(i, v, f"{v:.0f}" if v >= 20 else f"{v:.1f}", ha="center", va="bottom", fontsize=small,
                    color=fs.INK_SECONDARY)
        cx.set_ylim(0, z.max() * 1.35)
        for a_ in (ax, vx_ax, bx, cx):
            a_.axvline(split, color=fs.GRID, lw=1.0, zorder=0)
            a_.grid(axis="y", color=fs.GRID, lw=0.6, zorder=0)
            a_.set_axisbelow(True)
        ax.set_title(algo, fontweight="bold", fontsize=fs.BASE_SIZE + 1, pad=20)
        cx.set_xticks(x)
        cx.set_xticklabels([f"{SHORT.get(n, n)}\n{corpus[n]['n_rows'] / 1000:.0f}k" for n in order], fontsize=small)
        for xc, lab in ((split / 2, "binary"), ((split + len(order) - 1) / 2 + 0.25, "multiclass")):
            cx.annotate(lab, (xc, 0), xycoords=cx.get_xaxis_transform(), xytext=(0, -34), textcoords="offset points",
                        ha="center", va="top", fontsize=fs.BASE_SIZE - 1, color=fs.INK_SECONDARY)
        if j == 0:
            what = "wall time" if column == "wall_time_sec" else "evaluation time"
            ax.set_ylabel(f"(a) speedup over\nno cache ({what})")
            vx_ax.set_ylabel("(b) speedup of FEC 5%\nover exact cache")
            bx.set_ylabel("(c) share of evaluations\nreused by FEC 5%")
            cx.set_ylabel("(d) operators\nper program")
    fig.subplots_adjust(left=0.14, right=0.99, top=0.91, bottom=0.085, hspace=0.42, wspace=0.2)
    mid = (axes[0, 0].get_position().x0 + axes[0, -1].get_position().x1) / 2
    leg_a = [Line2D([], [], marker=mk, color=colour[m], mfc=colour[m], ls="none", ms=5, label=lab)
             for m, lab, mk in FIG_METHODS]
    leg_a.append(Line2D([], [], marker="o", color=fs.INK_SECONDARY, mfc="white", ls="none", ms=5,
                        label="hollow: not significant"))
    fig.legend(handles=leg_a, loc="lower center", bbox_to_anchor=(mid, axes[0, 0].get_position().y1 + 0.004),
               ncol=4, frameon=False, fontsize=small, handletextpad=0.3, columnspacing=1.2, borderaxespad=0)
    leg_c = [Patch(color=fs.BLUE, label="exact repeats"), Patch(color=fs.ORANGE, label="hits found only by the "
             "fingerprint"), Patch(color="white", label="(%: repeats among FEC's hits)")]
    fig.legend(handles=leg_c, loc="lower center", bbox_to_anchor=(mid, axes[2, 0].get_position().y1 + 0.004),
               ncol=3, frameon=False, fontsize=small, handlelength=1.2, handletextpad=0.4, columnspacing=1.2,
               borderaxespad=0)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".png":
        fig.savefig(path, dpi=200)
    else:                                                  # no dates or tool names: a rebuild gives the same file
        fig.savefig(path, dpi=fs.DPI, metadata={"CreationDate": None, "ModDate": None, "Producer": None,
                                                "Creator": None})
    plt.close(fig)
    return path


def datasets_info(names) -> dict:
    return {n: {k: datasets.dataset_record(n)[k] for k in ("n_rows", "n_classes")} for n in names}


PAPER_DATASETS = ("wine_quality", "electricity", "covertype", "dry_bean", "sleep", "accelerometer")
TIME_EXAMPLES = ("wine_quality", "covertype", "accelerometer")   # smallest and largest binary, multiclass with most work
TIME_PARTS = (("work", "evaluating programs (full data)", "#2a78d6"), ("fp", "fingerprints (5% of rows)", "#eb6834"),
              ("cache_ops", "cache keys and lookups", "#1baf7a"), ("rest", "rest of the run (selection, variation, ...)",
                                                                   "#d3d1cb"))


def time_figure(path: Path, examples=TIME_EXAMPLES) -> Path:
    """Where the time goes: per algorithm (rows) and example dataset (columns), one bar per method, its median
    wall time in the phase-timed runs as % of no cache, split into evaluating programs (full evaluation and
    compile), fingerprints, cache keys and lookups, and the rest of the run."""
    import figstyle as fs
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    df = table()
    p = df[(df.setup == PHASE_SETUP) & df.dataset.isin(examples)].copy()
    z = lambda c: p[c].fillna(0) if c in p else 0.0
    p["work"] = z("t_full_eval") + z("t_compile")
    p["fp"] = z("t_fp_eval") + z("t_fp_key")
    p["cache_ops"] = z("t_lookup") + z("t_store") + z("t_hit_return") + z("t_exact_key") + z("t_exact_lookup")
    med = p.groupby(["algorithm", "dataset", "method"])[["wall_time_sec", "work", "fp", "cache_ops"]].median()
    med["rest"] = (med.wall_time_sec - med.work - med.fp - med.cache_ops).clip(lower=0)
    corpus = datasets_info(examples)
    algos = [a for a in ("GE", "GP") if a in med.index.get_level_values(0)]
    fs.use()
    fig, axes = plt.subplots(len(algos), len(examples), figsize=(fs.TEXT_WIDTH, 1.35 + 1.25 * len(algos)),
                             sharey=True, squeeze=False)
    labels = {"baseline": "no cache", "exact": "exact cache", "fec": "FEC 5%", "exact_fec": "exact cache\n+ FEC 5%"}
    order = ["baseline", "exact", "fec", "exact_fec"]
    for i, a in enumerate(algos):
        for j, name in enumerate(examples):
            ax = axes[i, j]
            ref = med.loc[(a, name, "baseline")].wall_time_sec
            for k, m in enumerate(order):
                r, left = med.loc[(a, name, m)], 0.0
                for col, _lab, colour in TIME_PARTS:
                    w = 100 * r[col] / ref
                    ax.barh(k, w, left=left, height=0.62, color=colour, edgecolor="white", linewidth=0.8)
                    left += w
                ax.text(max(left, 100) + 3, k, f"{left:.0f}%", va="center", ha="left", fontsize=fs.BASE_SIZE - 1.5,
                        color=fs.INK)
            ax.set_xlim(0, 125)
            ax.axvline(100, color=fs.INK_SECONDARY, lw=0.6, ls=(0, (3, 2)))
            ax.set_yticks(range(4))
            ax.set_yticklabels([labels[m] for m in order], fontsize=fs.BASE_SIZE - 1)
            ax.set_xticks([0, 50, 100])
            ax.tick_params(axis="x", labelsize=fs.BASE_SIZE - 1.5)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            if i == 0:
                kind = "multiclass" if corpus[name]["n_classes"] > 2 else "binary"
                ax.set_title(f"{name.replace('_', ' ')}\n{kind}, {corpus[name]['n_rows'] / 1000:.0f}k rows",
                             fontsize=fs.BASE_SIZE - 0.5)
            if j == 0:
                ax.text(-0.62, 0.5, a, transform=ax.transAxes, fontweight="bold", fontsize=fs.BASE_SIZE + 1,
                        va="center", ha="center")
            if i == len(algos) - 1:
                ax.set_xlabel("run time, % of no cache", fontsize=fs.BASE_SIZE - 1)
    axes[0, 0].set_ylim(3.5, -0.5)                         # no cache on top (shared y: set once)
    fig.legend(handles=[Patch(color=c, label=lab) for _k, lab, c in TIME_PARTS], loc="upper center", ncol=2,
               frameon=False, fontsize=fs.BASE_SIZE - 1)
    fig.tight_layout(rect=(0.03, 0, 1, 0.86), w_pad=0.6, h_pad=0.8)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".png":
        fig.savefig(path, dpi=200)
    else:                                                  # no dates or tool names: a rebuild gives the same file
        fig.savefig(path, dpi=fs.DPI, metadata={"CreationDate": None, "ModDate": None, "Producer": None,
                                                "Creator": None})
    plt.close(fig)
    return path


SUPP_METHOD = {"baseline": "no cache", "exact": "exact cache", "fec": "FEC 5%", "exact_fec": "exact cache + FEC 5%"}


def supp_table(props: pd.DataFrame, datasets=PAPER_DATASETS) -> pd.DataFrame:
    """Table S21: one row per algorithm, dataset and method (headline runs, 30 seeds; phase columns from the
    phase-timed runs of the same seeds). Speedups are medians of per-seed ratios with 95 % bootstrap intervals and
    Holm-adjusted Wilcoxon p-values (as in §5.7)."""
    df = table()
    df = df[df.dataset.isin(set(datasets) & set(props.dataset))]      # only datasets of this build
    head = df[df.setup == SETUP]
    if head.empty:
        return pd.DataFrame()
    key = ["algorithm", "dataset", "method"]
    g = head.assign(reuse=(head.exact_hits + head.fec_hits) / head.n_evals).groupby(key)
    t = g.agg(seeds=("seed", "size"), wall_time_s=("wall_time_sec", "median"), eval_time_s=("eval_time_sec", "median"),
              evaluator_calls=("n_evals", "median"), full_evals=("n_full_evals", "median"),
              fingerprint_evals=("n_fingerprint_evals", "median"), exact_hits=("exact_hits", "median"),
              fingerprint_hits=("fec_hits", "median"), reuse_share=("reuse", "median"),
              operators_per_program=("avg_operators", "mean")).reset_index()
    for col, tag in (("wall_time_sec", "wall"), ("eval_time_sec", "eval")):
        st = stats(head, col)
        for ref, rt in (("baseline", "none"), ("exact", "exact")):
            x = st[st.ref == ref].rename(columns={"median": f"speedup_{tag}_vs_{rt}", "lo": f"speedup_{tag}_vs_{rt}_lo",
                                                  "hi": f"speedup_{tag}_vs_{rt}_hi", "p_holm": f"p_holm_{tag}_vs_{rt}"})
            cols = [f"speedup_{tag}_vs_{rt}", f"speedup_{tag}_vs_{rt}_lo", f"speedup_{tag}_vs_{rt}_hi",
                    f"p_holm_{tag}_vs_{rt}"]
            t = t.merge(x[["algorithm", "dataset", "method"] + cols], on=key, how="left")
    k3 = ["algorithm", "dataset", "seed"]
    d = head[k3 + ["method", "test_accuracy", "peak_rss_bytes"]].merge(
        head[head.method == "baseline"][k3 + ["test_accuracy", "peak_rss_bytes"]], on=k3, suffixes=("", "_b"))
    d = d.assign(dacc=100 * (d.test_accuracy - d.test_accuracy_b), rss=d.peak_rss_bytes / d.peak_rss_bytes_b)
    t = t.merge(d.groupby(key).agg(test_acc_diff_pp=("dacc", "median"), peak_rss_ratio=("rss", "median"))
                .reset_index(), on=key, how="left")
    p = df[df.setup == PHASE_SETUP].copy()
    if len(p):
        z = lambda c: p[c].fillna(0) if c in p else 0.0
        p["fp"], p["key"] = z("t_fp_eval") + z("t_fp_key"), z("t_exact_key") + z("t_exact_lookup")
        p["fp_share"], p["key_share"] = p.fp / p.wall_time_sec, p.key / p.wall_time_sec
        t = t.merge(p.groupby(key).agg(fingerprint_time_share=("fp_share", "median"),
                                        exact_key_time_share=("key_share", "median")).reset_index(), on=key, how="left")
        ret = _phase_table(df).groupby(["algorithm", "dataset"])["return"].median().rename("eval_saved_per_fp_second")
        t = t.merge(ret.reset_index().assign(method="fec"), on=key, how="left")
    info = props.set_index("dataset")[["rows", "classes"]]
    t = t.join(info, on="dataset")
    order = {m: i for i, m in enumerate(METHODS)}
    t = t.assign(_o=t.method.map(order), _k=t.classes > 2).sort_values(["algorithm", "_k", "rows", "_o"]) \
        .drop(columns=["_o", "_k"])
    t["method"] = t.method.map(SUPP_METHOD)
    first = ["algorithm", "dataset", "rows", "classes", "method", "seeds"]
    return t[first + [c for c in t.columns if c not in first]].reset_index(drop=True)


def _rng(s: pd.Series, digits: int = 2) -> tuple[str, str]:
    return f"{s.min():.{digits}f}", f"{s.max():.{digits}f}"


def _phase_table(df: pd.DataFrame) -> pd.DataFrame:
    """Phase-timed runs, per (algorithm, dataset, seed): fingerprint share of FEC's wall time, evaluation work FEC saved
    per second of fingerprint and cache work, exact-key share of the exact cache's wall time, and the share of FEC's
    fingerprint time that the exact layer skipped."""
    p = df[df.setup == PHASE_SETUP].copy()
    if p.empty:
        return pd.DataFrame()
    z = lambda c: p[c].fillna(0) if c in p else 0.0
    p["fp"] = z("t_fp_eval") + z("t_fp_key")
    p["cache_ops"] = z("t_lookup") + z("t_store") + z("t_hit_return") + z("t_exact_key") + z("t_exact_lookup")
    p["work"] = z("t_full_eval") + z("t_compile")
    p["key"] = z("t_exact_key") + z("t_exact_lookup")
    k = ["algorithm", "dataset", "seed"]
    by = {m: g.set_index(k) for m, g in p.groupby("method")}
    if not {"baseline", "exact", "fec", "exact_fec"} <= set(by):
        return pd.DataFrame()
    b, e, f, ef = by["baseline"], by["exact"], by["fec"], by["exact_fec"]
    return pd.DataFrame({"fp_wall": f.fp / f.wall_time_sec, "return": (b.work - f.work) / (f.fp + f.cache_ops),
                         "key_wall": e.key / e.wall_time_sec, "skip": (f.fp - ef.fp) / f.fp,
                         "outside": b.wall_time_sec.sub(b.eval_time_sec) / b.wall_time_sec}).dropna()


def paper_numbers(keep, props: pd.DataFrame, tt=lambda n: n) -> tuple[dict, list[tuple[str, str, bool]]]:
    """Macros \\resCC... for §5.7 (FEC compared with an exact cache) and the claims its wording rests on. Only paper
    datasets with all four methods and 30 seeds in the headline setup count; `tt` formats a dataset name."""
    df = table()
    df = df[df.dataset.isin(set(keep) & set(PAPER_DATASETS))]       # the six datasets the paper reports
    if df.empty:
        return {}, []
    full = df[df.setup == SETUP].groupby(["algorithm", "dataset"]).method.agg(lambda m: m.value_counts().min()
                                                                               if m.nunique() == 4 else 0)
    done = full[full >= 30].index
    df = df.set_index(["algorithm", "dataset"]).loc[lambda d: d.index.isin(done)].reset_index()
    if df.empty:
        return {}, []
    head = df[df.setup == SETUP]
    classes = props.set_index("dataset")["classes"]
    multi = lambda names: [n for n in names if classes.get(n, 2) > 2]
    names = lambda xs: ", ".join(tt(n) for n in xs[:-1]) + (" and " if len(xs) > 1 else "") + (tt(xs[-1]) if xs else "none")
    st = stats(head, "wall_time_sec")
    hs = hit_shares(head).set_index(["algorithm", "dataset"])
    s = st.set_index(["algorithm", "dataset", "method", "ref"])
    sig = lambda r: r.p_holm < 0.05
    out, claims = {}, []
    ds = sorted(set(head.dataset))
    out["CCNdatasets"], out["CCNmulti"] = str(len(ds)), str(len(multi(ds)))
    out["CCNbinary"] = str(len(ds) - len(multi(ds)))
    out["CCNruns"] = f"{len(df):,}".replace(",", "{,}")
    out["CCNcells"] = str(len(done))
    slower_rep, faster_rep = [], []
    never_slower, better, pairs, rss_max = True, 0, 0, {}
    for a in ("GE", "GP"):
        if a not in set(head.algorithm):
            continue
        sa = st[st.algorithm == a].set_index(["dataset", "method", "ref"])
        names_a = sorted(set(head[head.algorithm == a].dataset), key=lambda n: (classes.get(n, 2) > 2, n))
        ex_runs = head[(head.algorithm == a) & (head.method == "exact")].groupby("dataset")[["exact_hits", "n_evals"]].sum()
        exact_rate = ex_runs.exact_hits / ex_runs.n_evals      # exact repeats along the baseline's path
        for kind, sel in (("Bin", [n for n in names_a if classes.get(n, 2) <= 2]), ("Multi", multi(names_a))):
            if not sel:
                continue
            ex = pd.Series([sa.loc[(n, "exact", "baseline")]["median"] for n in sel])
            out[f"{a}CCExact{kind}Min"], out[f"{a}CCExact{kind}Max"] = _rng(ex)
            rep = pd.Series([100 * exact_rate[n] for n in sel])
            out[f"{a}CCRepeat{kind}Min"], out[f"{a}CCRepeat{kind}Max"] = _rng(rep, 0)
            fe = pd.Series([sa.loc[(n, "fec", "baseline")]["median"] for n in sel])
            out[f"{a}CCFec{kind}Min"], out[f"{a}CCFec{kind}Max"] = _rng(fe)
            both = pd.Series([sa.loc[(n, "exact_fec", "fec")]["median"] for n in sel])
            out[f"{a}CCBothVsFec{kind}Min"], out[f"{a}CCBothVsFec{kind}Max"] = _rng(both)
        ex_all = pd.Series([sa.loc[(n, "exact", "baseline")]["median"] for n in names_a])
        out[f"{a}CCExactMin"], out[f"{a}CCExactMax"] = _rng(ex_all)
        rep_all = pd.Series([100 * exact_rate[n] for n in names_a])
        out[f"{a}CCRepeatMin"], out[f"{a}CCRepeatMax"] = _rng(rep_all, 0)
        fp_only = pd.Series([100 * hs.loc[(a, n)].fingerprint_only for n in names_a])
        out[f"{a}CCFpOnlyMin"], out[f"{a}CCFpOnlyMax"] = _rng(fp_only, 0)
        fvx = {n: sa.loc[(n, "fec", "exact")] for n in names_a}
        fast = [n for n in names_a if sig(fvx[n]) and fvx[n]["median"] > 1]
        slow = [n for n in names_a if sig(fvx[n]) and fvx[n]["median"] < 1]
        out[f"{a}CCFecFasterN"], out[f"{a}CCFecSlowerN"] = str(len(fast)), str(len(slow))
        out[f"{a}CCFecFasterNames"], out[f"{a}CCFecSlowerNames"] = names(fast), names(slow)
        top = max(names_a, key=lambda n: fvx[n]["median"])
        out[f"{a}CCFecVsExactMax"], out[f"{a}CCFecVsExactMaxName"] = f"{fvx[top]['median']:.2f}", tt(top)
        if fast:
            out[f"{a}CCFecVsExactFastMin"] = f"{min(fvx[n]['median'] for n in fast):.2f}"
        if slow:
            out[f"{a}CCFecVsExactSlowMin"] = f"{min(fvx[n]['median'] for n in slow):.2f}"
        slower_rep += [100 * hs.loc[(a, n)].repeat_of_hits for n in slow]
        faster_rep += [100 * hs.loc[(a, n)].repeat_of_hits for n in fast]
        if a == "GE":                                      # §6.3: the binary and the multiclass case, one by one
            for n, key in (("covertype", "Cover"), ("accelerometer", "Accel")):
                if n in names_a:
                    out[f"GECC{key}RepeatOfHits"] = f"{100 * hs.loc[(a, n)].repeat_of_hits:.0f}"
                    out[f"GECC{key}Repeat"] = f"{100 * exact_rate[n]:.0f}"
                    out[f"GECC{key}Exact"] = f"{sa.loc[(n, 'exact', 'baseline')]['median']:.2f}"
                    out[f"GECC{key}FecVsExact"] = f"{fvx[n]['median']:.2f}"
            if {"covertype", "accelerometer"} <= set(names_a):
                claims.append(("cc/GE/case-cover-accel", "§6.3: FEC 5% was significantly slower than the exact cache "
                               "on covertype and significantly faster on accelerometer",
                               "covertype" in slow and "accelerometer" in fast))
        for n in names_a:                                  # exact cache + FEC 5% against each single cache
            r_e, r_f = sa.loc[(n, "exact_fec", "exact")], sa.loc[(n, "exact_fec", "fec")]
            never_slower &= not ((sig(r_e) and r_e["median"] < 1) or (sig(r_f) and r_f["median"] < 1))
            better += int((sig(r_e) and r_e["median"] > 1) or (sig(r_f) and r_f["median"] > 1))
        # accuracy and memory, paired by seed against no cache
        h = head[head.algorithm == a].set_index(["dataset", "seed"])
        b = h[h.method == "baseline"]
        for m, tag in (("exact", "Exact"), ("fec", "Fec"), ("exact_fec", "Both")):
            x = h[h.method == m]
            rss = (x.peak_rss_bytes / b.peak_rss_bytes).groupby(level=0).median()
            out[f"{a}CCRss{tag}Max"] = f"{rss.max():.2f}"
            rss_max[a] = max(rss_max.get(a, 0), rss.max())
            out[f"{a}CCRssMax"] = f"{rss_max[a]:.2f}"
            if m == "exact":
                same = bool(((x.test_accuracy - b.test_accuracy).abs() < 1e-12).all())
                claims.append((f"cc/{a}/exact-same-accuracy", f"§5.7 {a}: the exact cache gave the baseline's "
                               "accuracy on every seed", same))
                pairs += len(x)
            if m == "fec":
                d = (100 * (x.test_accuracy - b.test_accuracy)).groupby(level=0).median()
                pp = lambda v: "0.0" if abs(v) < 0.05 else f"{v:+.1f}"
                out[f"{a}CCFecDaccMin"], out[f"{a}CCFecDaccMax"] = pp(d.min()), pp(d.max())
    out["CCBothBetterN"] = str(better)
    out["CCExactPairs"] = str(pairs)
    claims.append(("cc/both-never-slower", "§5.7, §7: exact cache + FEC 5% was never significantly slower than "
                   "the exact cache or FEC 5% alone", never_slower))
    if slower_rep and faster_rep:
        out["CCSlowerRepeatMin"], out["CCFasterRepeatMax"] = f"{min(slower_rep):.0f}", f"{max(faster_rep):.0f}"
        claims.append(("cc/repeat-split", "§5.7: FEC 5% was slower than the exact cache only where exact repeats "
                       "made up more of FEC's hits than on any dataset where it was faster",
                       min(slower_rep) > max(faster_rep)))
    claims.append(("cc/gp-never-slower", "§5.7: FEC 5% was not significantly slower than the exact cache on any GP "
                   "dataset", out.get("GPCCFecSlowerN") == "0"))
    claims.append(("cc/six-datasets", "§5.7: the comparison reports the six selected datasets",
                   set(ds) == set(PAPER_DATASETS)))
    if "GE" in set(head.algorithm):
        ge = st[st.algorithm == "GE"].set_index(["dataset", "method", "ref"])
        gb = [n for n in set(head[head.algorithm == "GE"].dataset) if classes.get(n, 2) <= 2]
        gm = [n for n in set(head[head.algorithm == "GE"].dataset) if classes.get(n, 2) > 2]
        claims.append(("cc/ge-binary-repeats", "§7: in GE on binary data, exact repeats made up most of FEC's hits "
                       "(every binary dataset)", all(hs.loc[("GE", n)].repeat_of_hits > 0.5 for n in gb)))
        claims.append(("cc/ge-binary-exact-enough", "§7: in GE on binary data, the exact cache alone was about as fast "
                       "or faster (FEC 5% not significantly faster on any binary dataset)",
                       not any(sig(ge.loc[(n, "fec", "exact")]) and ge.loc[(n, "fec", "exact")]["median"] > 1 for n in gb)))
        claims.append(("cc/ge-multi-most", "§7: FEC 5% faster than the exact cache on most multiclass GE datasets",
                       2 * sum(sig(ge.loc[(n, "fec", "exact")]) and ge.loc[(n, "fec", "exact")]["median"] > 1
                               for n in gm) > len(gm)))
    if "GP" in set(head.algorithm):
        n_gp = len(set(head[head.algorithm == "GP"].dataset))
        claims.append(("cc/gp-most", "§7: FEC 5% faster than the exact cache on most GP datasets",
                       2 * int(out.get("GPCCFecFasterN", 0)) > n_gp))
    claims.append(("cc/gp-fec-wins-more", "§5.7, §6: FEC 5% beat the exact cache on more GP datasets than GE "
                   "datasets", int(out.get("GPCCFecFasterN", 0)) >= int(out.get("GECCFecFasterN", 0))))
    ph = _phase_table(df)
    if len(ph):
        med = ph.groupby(["algorithm", "dataset"]).median()
        out["CCPhaseNdatasets"] = str(med.reset_index().dataset.nunique())
        for a in ("GE", "GP"):
            if a not in med.index.get_level_values(0):
                continue
            m = med.loc[a]
            out[f"{a}CCFpWallMin"], out[f"{a}CCFpWallMax"] = _rng(100 * m.fp_wall, 0)
            out[f"{a}CCReturnMin"], out[f"{a}CCReturnMax"] = _rng(m["return"], 1)
            out[f"{a}CCKeyWallMax"] = f"{100 * m.key_wall.max():.1f}"
            out[f"{a}CCSkipMin"], out[f"{a}CCSkipMax"] = _rng(100 * m.skip, 0)
        out["CCFpWallMin"], out["CCFpWallMax"] = _rng(100 * med.fp_wall, 0)
        out["CCReturnMin"], out["CCReturnMax"] = _rng(med["return"], 1)
        low = med[med["return"] < 1.5].reset_index()
        out["CCBreakEvenNames"] = "; ".join(f"{r.algorithm} on {tt(r.dataset)}" for r in low.itertuples()) or "none"
        out["CCBreakEvenN"] = str(len(low))
        o = med.outside.idxmax()
        out["CCOutsideMax"], out["CCOutsideMaxName"] = f"{100 * med.outside.max():.0f}", f"{o[0]} on {tt(o[1])}"
    return out, claims


def complete_datasets(n_seeds: int = 30) -> list[str]:
    """Datasets whose headline runs have all four methods for both algorithms at n_seeds seeds (the laptop checks on
    appendicitis and prnn_crabs have two)."""
    d = table()
    d = d[d.setup == SETUP].groupby(["dataset", "algorithm", "method"]).size().unstack(["algorithm", "method"])
    return sorted(d.index[(d.reindex(columns=pd.MultiIndex.from_product([["GE", "GP"], list(METHODS)])) >= n_seeds)
                  .all(axis=1)])


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "figure":                  # python cache_compare.py figure <out> [wall|eval] [GE,GP]
        col = "eval_time_sec" if len(argv) > 2 and argv[2] == "eval" else "wall_time_sec"
        algos = tuple(argv[3].split(",")) if len(argv) > 3 else ("GE", "GP")
        print(figure(Path(argv[1]), col, list(PAPER_DATASETS), algos))
        return 0
    if argv and argv[0] == "time-figure":             # python cache_compare.py time-figure <out>
        print(time_figure(Path(argv[1])))
        return 0
    if not argv or argv[0] not in ("check", "summary"):
        print(__doc__)
        return 1
    algorithm = argv[1] if len(argv) > 1 else None
    if argv[0] == "check":
        paths = load_runs(algorithm)
        res = [check_twin(p) for p in paths]
        for r in res:
            if not r["ok"]:
                print(f"FAIL {r['path']}: {', '.join(r['mismatches'])}")
        print(f"check: {sum(r['ok'] for r in res)} of {len(res)} cache-comparison runs reproduce their stored twins")
        return 0 if all(r["ok"] for r in res) else 1
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(summary(algorithm).round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
