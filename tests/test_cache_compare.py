"""Tests for the timed cache comparison: exact cache, exact + FEC, setups, batch plan, store exclusion."""
import math

import numpy as np

import batch
import cache_compare
import fec
import ge
import results


class Ind:
    def __init__(self, phenotype, invalid=False):
        self.phenotype, self.invalid = phenotype, invalid


X = np.array([[0.5, -1.0, 2.0, -3.0]])
Y = np.array([1, 0, 1, 1])
PROGRAMS = ["greater_than_or_equal(x[0],+0.00)", "greater_than_or_equal(x[0],-2.00)",   # same on rows 0.5, 2.0
            "greater_than_or_equal(x[0],+0.00)", "less_than_or_equal(+1.00,+2.00)",       # repeat; constant: invalid
            "less_than_or_equal(+1.00,+2.00)", "greater_than_or_equal(x[0],-2.00)", "less_than_or_equal(x[0],+1.00)"]


def test_exact_cache_returns_the_baseline_value_and_hits_only_on_the_same_text():
    ev = fec.ExactCacheEvaluator()
    for p in PROGRAMS:
        a, b = ev(Ind(p), [X, Y])[0], ge.fitness(Ind(p), [X, Y])[0]
        assert a == b or (math.isnan(a) and math.isnan(b))
    s = ev.summary()
    assert s["exact_hits"] == 2                       # the two valid repeats; the invalid repeat is evaluated again
    assert s["misses"] == len(PROGRAMS) - 2 and s["exact_cache_size"] == 3
    assert math.isnan(ev(Ind("x", invalid=True), [X, Y])[0]) and ev.last_outcome == "invalid"


def test_exact_layer_gives_the_values_of_plain_fec():
    plain, layered = fec.FECEvaluator(X[:, [0, 2]]), fec.FECEvaluator(X[:, [0, 2]], exact=True)
    for p in PROGRAMS + PROGRAMS[::-1]:
        a, b = plain(Ind(p), [X, Y])[0], layered(Ind(p), [X, Y])[0]
        assert a == b or (math.isnan(a) and math.isnan(b))
    s, t = plain.summary(), layered.summary()
    assert t["exact_hits"] > 0 and t["exact_hits"] + t["hits"] == s["hits"] and t["misses"] == s["misses"]
    assert "exact_hits" not in s                      # plain FEC records unchanged


def test_exact_layer_refused_in_diagnostic_runs():
    try:
        fec.FECEvaluator(X[:, [0]], diagnostic=True, exact=True)
    except ValueError:
        return
    raise AssertionError("exact layer accepted in a diagnostic run")


def test_runs_retrace_their_twins_in_memory():
    """Small population: exact == baseline and exact_fec == fec, run by run (no stored twin needed)."""
    small = {"population": 60, "generations": 3}
    fec_opts = {"fraction": 0.05, "sampler": "random"}
    pairs = [(ge.run("appendicitis", 30, small, compare=True), ge.run("appendicitis", 30, small, compare=True, exact=True)),
             (ge.run("appendicitis", 30, small, fec_opts, compare=True),
              ge.run("appendicitis", 30, small, fec_opts, compare=True, exact=True))]
    for twin, run in pairs:
        assert cache_compare.compare(run, twin) == []
    assert pairs[0][1]["mode"] == "exact" and pairs[1][1]["mode"] == "exact_fec"
    assert pairs[0][1]["setup"].startswith("cache_compare_p") and "peak_rss_bytes" in pairs[0][1]


def test_setups_and_twin_paths():
    assert cache_compare.setup({}, False) == "cache_compare" and cache_compare.setup({}, True) == "cache_compare_phase"
    rec = {"setup": "cache_compare_phase", "algorithm": "GP", "dataset": "d", "seed": 31, "mode": "exact_fec",
           "fec": {"sampler": "random", "fraction": 0.05}}
    assert cache_compare.twin_path(None, rec).parts[-5:] == ("gp", "default", "d", "fec_random_frac0.05", "seed31.json")
    assert cache_compare.twin_path(None, {**rec, "mode": "exact", "fec": {}}).parts[-2] == "baseline"
    assert all(s.startswith(results.SEPARATE_SETUPS) for s in ("cache_compare", "cache_compare_phase"))


def test_batch_plans_four_interleaved_methods():
    exp = {"name": "t", "datasets": ["prnn_crabs"], "seeds": [30, 31], "samplers": ["random"], "fractions": [0.05],
           "params": {}, "hive": {"workers": None, "max_busy": 0.1}, "cache_compare": True}
    jobs = batch.plan(exp)
    assert len(jobs) == 2 * 4 and {j.phase for j in jobs} == {"timing"}
    assert {j.tag for j in jobs} == {"baseline", "exact", "fec_random_frac0.05", "exact_fec_random_frac0.05"}
    assert [j.seed for j in jobs] == [30] * 4 + [31] * 4
    ex = next(j for j in jobs if j.tag == "exact")
    assert "--exact-cache" in ex.command() and "--fraction" not in ex.command() and "--cache-compare" in ex.command()
    assert ex.out.parts[-4:-1] == ("cache_compare", "prnn_crabs", "exact")
    both = next(j for j in jobs if j.tag.startswith("exact_fec"))
    assert {"--exact-cache", "--fraction"} <= set(both.command())
    assert batch.plan({**exp, "phase_timing": True})[0].setup == "cache_compare_phase"
