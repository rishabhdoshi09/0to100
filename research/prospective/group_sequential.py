"""Group-sequential confirmation of ranking information (protocol amendment 3, 2 Dec 2026, before any outcome).

**What changed and why.** Amendment 2 calibrated the boundary on independent Gaussian formation ICs and claimed
the factor-neutral ICs of non-overlapping formations were independent. They need not be: a persistent residual
component makes the series serially dependent, and a crash-prone exposure makes it negatively skewed. The
independent ChatGPT audit (QT-GS-01, `docs/audits/2026-12-02-gpt-independent-sequential-audit.md`) measured the
amendment-2 boundary at 11.7% (AR 0.3), 23.0% (AR 0.6) and 17.6% (skew -2) for a nominal 5%; this module's tests
reproduce that with ``calibration="iid"``. Bonferroni cannot repair individually invalid tests.

**What it is now.**
- The statistic ("AJ") is the one-sided t of the mean factor-neutral rank IC over NON-OVERLAPPING formations at
  the candidate's pre-registered information horizon, made less sensitive to the two failure modes before any
  calibration: Johnson's (1978) skewness correction of the numerator, and an AR(1) variance inflation
  (1 + r) / (1 - r) with Kendall's small-sample bias correction of r (inflation only, r clipped to [0, 0.8]).
  With the plain t, the envelope-calibrated boundary had 7.6% power at IC 0.03 (two years, one stream); with AJ,
  24.3% (`sequential_validity_2026-12-02.md`). It is evaluated only at PLANNED counts of valid formations
  (monthly inspection adds no look).
- The O'Brien-Fleming-shape constant is calibrated so that the crossing probability stays at or below alpha / m
  under EVERY process of a pre-registered stress ENVELOPE, with a Monte Carlo margin (the upper 95% bound of each
  estimated rate must be <= alpha / m). Calibration and validation use disjoint seeds.
- The envelope is set from Indian data, not chosen freely (`docs/research/sequential_validity_2026-12-02.md`):
  over 2005-2026 the momentum factor's monthly return relative to the Nifty 500 has lag-1 autocorrelation 0.04
  (95% upper bound 0.16) and skew -0.78 (95% interval -1.08 to -0.49). The envelope allows AR(1) 0.3, skew -1.5,
  t(3) tails, persistent volatility regimes and AR 0.3 with skew -1.5 together.
- **Limits, stated rather than hidden.** Outside the envelope the error is not guaranteed (AR 0.6 and skew -2 are
  reported in the study). No test on two years of observations can tell a positive mean from a zero-mean series
  whose losses are rarer than once per window (the peso problem). Each look therefore also checks the observed
  series against the envelope and DOWNGRADES the result to exploratory when the data give evidence of a breach,
  when the series is too short to check (fewer than ``CHECK_MIN_N`` = 12 valid formations; so the confirmatory
  schedule starts at 12), or when too many planned formations lack a statistic (coverage).
- A confirmation is ranking INFORMATION, never profit and never authority: the registered rules alone advance or
  reject a candidate.
"""
from __future__ import annotations

import functools
import math
import numbers

import numpy as np
from scipy import stats

CAL_SEED = 20261202                     # calibration only; validation uses other seeds (tests, study)
CAL_REPS = 40000
ENVELOPE = (("GAUSS", 0.0, 0.0), ("T3", 0.0, 0.0), ("AR", 0.3, 0.0), ("SKEW", 0.0, -1.5),
            ("AR_SKEW", 0.3, -1.5), ("REGIME", 0.0, 0.0))
ENVELOPE_RHO, ENVELOPE_SKEW = 0.3, -1.5
MAX_MISSING_SHARE = 0.25                # more missing planned formations than this: coverage too poor to confirm
CHECK_MIN_N = 12                        # envelope checks need at least this many observations


# ----------------------------------------------------------------------------------------- null processes --
def simulate(process: str, reps: int, n: int, rng: np.random.Generator, rho: float = 0.0,
             skew: float = 0.0) -> np.ndarray:
    """Zero-mean null formation-IC paths (reps x n). Scale is irrelevant to a t statistic."""
    def innov(shape):
        if skew:
            k = 4.0 / skew ** 2                                 # standardised gamma with the requested skew
            g = (rng.gamma(k, 1.0, shape) - k) / math.sqrt(k)
            return g if skew > 0 else -g
        return rng.normal(0.0, 1.0, shape)
    if process == "GAUSS":
        return rng.normal(0.0, 1.0, (reps, n))
    if process == "T3":
        return rng.standard_t(3, (reps, n)) / math.sqrt(3.0)
    if process in ("SKEW", "AR", "AR_SKEW"):
        e = innov((reps, n))
        if not rho:
            return e
        x = np.empty_like(e)
        x[:, 0] = e[:, 0]
        a = math.sqrt(1.0 - rho * rho)
        for j in range(1, n):
            x[:, j] = rho * x[:, j - 1] + a * e[:, j]
        return x
    if process == "REGIME":
        # persistent high-volatility spells (sd x2) covering ~30% of formations; Markov stay probability 0.9
        high = np.zeros((reps, n), dtype=bool)
        high[:, 0] = rng.random(reps) < 0.3
        u = rng.random((reps, n))
        for j in range(1, n):
            high[:, j] = np.where(high[:, j - 1], u[:, j] < 0.9, u[:, j] < 0.1 * 0.3 / 0.7)
        return rng.normal(0.0, 1.0, (reps, n)) * np.where(high, 2.0, 1.0)
    raise ValueError(f"unknown process {process}")


STATISTICS = ("AJ", "t")


def _z_at(X: np.ndarray, n: int, statistic: str) -> np.ndarray:
    """z score of the one-sided statistic on the first n columns of each row (the SAME code is used for
    calibration, validation and the observed series)."""
    x = X[:, :n]
    m = x.mean(axis=1)
    d = x - m[:, None]
    s2 = np.maximum((d * d).sum(axis=1) / (n - 1), 1e-300)
    num = m
    if statistic == "AJ":
        m3 = (d ** 3).mean(axis=1)
        num = m + m3 / (6.0 * s2 * n) + m3 * m * m / (3.0 * s2 * s2)        # Johnson (1978)
    t = num / np.sqrt(s2 / n)
    if statistic == "AJ":
        r = (d[:, 1:] * d[:, :-1]).sum(axis=1) / np.maximum((d * d).sum(axis=1), 1e-300)
        r = np.clip(r + (1.0 + 3.0 * r) / n, 0.0, 0.8)                     # Kendall bias correction; inflate only
        t = t / np.sqrt((1.0 + r) / (1.0 - r))
    elif statistic != "t":
        raise ValueError(f"statistic must be one of {STATISTICS}")
    return stats.norm.isf(stats.t.sf(t, n - 1))                            # stable in the upper tail


def _z_paths(X: np.ndarray, looks: tuple, statistic: str = "AJ") -> np.ndarray:
    return np.column_stack([_z_at(X, n, statistic) for n in looks])


def _crossing_rate(Z: np.ndarray, c: float, looks: tuple) -> float:
    scale = np.sqrt(looks[-1] / np.asarray(looks, dtype=float))
    return float(np.mean(np.any(Z >= c * scale, axis=1)))


def _ucb(p: float, n: int) -> float:
    return p + 1.96 * math.sqrt(max(p * (1 - p), 1.0 / n) / n)


@functools.lru_cache(maxsize=64)
def boundary_constant(looks: tuple, alpha: float, calibration: str = "envelope", statistic: str = "AJ",
                      reps: int = CAL_REPS, seed: int = CAL_SEED) -> float:
    """O'Brien-Fleming-shape constant C (boundary at look k: C * sqrt(n_K / n_k) on the z scale).
    ``envelope``: every envelope process's upper Monte Carlo bound <= alpha. ``iid``: amendment 2 (Gaussian only,
    point estimate, used with the plain t), kept to reproduce the audit's failure."""
    procs = ENVELOPE if calibration == "envelope" else (("GAUSS", 0.0, 0.0),) if calibration == "iid" else None
    if procs is None:
        raise ValueError("calibration must be 'envelope' or 'iid'")
    Zs = []
    for i, (p, rho, sk) in enumerate(procs):
        rng = np.random.default_rng([seed, i])
        Zs.append(_z_paths(simulate(p, reps, looks[-1], rng, rho=rho, skew=sk), looks, statistic))
    margin = calibration == "envelope"
    lo, hi = 0.5, 12.0
    for _ in range(50):
        c = (lo + hi) / 2
        worst = max((_ucb(r, reps) if margin else r) for r in (_crossing_rate(Z, c, looks) for Z in Zs))
        lo, hi = (c, hi) if worst > alpha else (lo, c)
    return hi


def stress(looks: tuple, alpha: float, *, processes, reps: int = 50000, seed: int = 821603,
           calibration: str = "envelope", statistic: str = "AJ", mean_shift: float = 0.0) -> dict:
    """Validation on FRESH seeds: crossing rate (or power, with ``mean_shift`` in sd units) per process."""
    c = boundary_constant(tuple(looks), alpha, calibration, statistic)
    out = {}
    for i, (p, rho, sk) in enumerate(processes):
        X = simulate(p, reps, looks[-1], np.random.default_rng([seed, 1000 + i]), rho=rho, skew=sk)
        sd = X.std()
        k = int(round(_crossing_rate(_z_paths(X + mean_shift * sd, looks, statistic), c, looks) * reps))
        ci = stats.binomtest(k, reps).proportion_ci(0.95, method="wilson")
        out[f"{p}(rho={rho},skew={sk})"] = (k / reps, float(ci.low), float(ci.high))
    return {"constant": c, "rates": out}


# --------------------------------------------------------------------------------------------- evaluate --
def _validate(looks, alpha, m) -> tuple:
    if not isinstance(looks, (tuple, list)) or len(looks) == 0:
        raise ValueError("the look schedule must be a non-empty sequence of planned formation counts")
    if any(isinstance(n, bool) or not isinstance(n, numbers.Integral) for n in looks):
        raise ValueError("planned looks must be integers (counts of formations)")
    looks = tuple(int(n) for n in looks)
    if any(n < 3 for n in looks) or list(looks) != sorted(set(looks)):
        raise ValueError("planned looks must be strictly increasing and at least 3 formations each")
    if isinstance(alpha, bool) or not isinstance(alpha, numbers.Real) or not 0.0 < float(alpha) < 0.5:
        raise ValueError("alpha must be in (0, 0.5)")
    if isinstance(m, bool) or not isinstance(m, numbers.Integral) or int(m) < 1:
        raise ValueError("m (confirmatory family size) must be a positive integer")
    return looks, float(alpha), int(m)


def envelope_check(x: np.ndarray) -> dict:
    """Evidence that the observed series lies OUTSIDE the envelope: the one-sided 90% bound of lag-1
    autocorrelation above ENVELOPE_RHO, or of skewness below ENVELOPE_SKEW. Point estimates alone never downgrade."""
    n = len(x)
    if n < CHECK_MIN_N:
        return {"checked": False, "n": n, "breach": False}
    d = x - x.mean()
    r1 = float((d[1:] * d[:-1]).sum() / (d * d).sum()) if (d * d).sum() > 0 else 0.0
    r1_low = float(np.tanh(np.arctanh(np.clip(r1, -0.999, 0.999)) - 1.2816 / math.sqrt(max(n - 3, 1))))
    sk = float(stats.skew(x)) if x.std() > 0 else 0.0
    sk_high = sk + 1.2816 * math.sqrt(6.0 * n * (n - 1) / ((n - 2) * (n + 1) * (n + 3)))
    breach = r1_low > ENVELOPE_RHO or sk_high < ENVELOPE_SKEW
    return {"checked": True, "n": n, "lag1_autocorr": r1, "lag1_lower90": r1_low, "skew": sk,
            "skew_upper90": sk_high, "breach": bool(breach)}


def evaluate(series, looks, *, alpha: float = 0.05, m: int = 1, calibration: str = "envelope",
             statistic: str = "AJ") -> dict:
    """Apply the design to the formations observed so far, in formation order. ``series`` holds one value per
    planned formation; None or a non-finite value is a formation WITHOUT a statistic (missing), excluded from the
    look counts and recorded in the coverage ledger. ``looks``: planned cumulative counts of VALID formations."""
    looks, alpha, m = _validate(looks, alpha, m)
    if statistic not in STATISTICS:
        raise ValueError(f"statistic must be one of {STATISTICS}")
    raw = list(series)
    valid = [(i, float(v)) for i, v in enumerate(raw) if v is not None and np.isfinite(v)]
    x = np.asarray([v for _, v in valid], dtype=float)
    c = boundary_constant(looks, alpha / m, calibration, statistic)
    N = looks[-1]
    done = []
    for k, n in enumerate(looks):
        if len(x) < n:
            break
        xs = x[:n]
        # formations planned up to this look's n-th valid formation, and how many of them lack a statistic
        planned = valid[n - 1][0] + 1
        missing_share = (planned - n) / planned
        sd = float(xs.std(ddof=1))
        # floating point leaves a constant series with sd ~1e-17, not 0: judge constancy by the range
        if not sd > 0 or float(xs.max() - xs.min()) <= 1e-12 * max(1.0, float(np.abs(xs).max())):
            done.append({"look": k + 1, "formations": n, "status": "INVALID_CONSTANT_SERIES", "crossed": False})
            break
        t = float(xs.mean() / (sd / math.sqrt(n)))
        z = float(_z_at(xs[None, :], n, statistic)[0])
        bound = c * math.sqrt(N / n)
        done.append({"look": k + 1, "formations": n, "planned_formations": planned, "missing_share": missing_share,
                     "t": t, "z": z, "boundary_z": bound, "crossed": z >= bound, "envelope": envelope_check(xs)})
        if z >= bound:
            break
    last = done[-1] if done else None
    crossed = bool(last and last.get("crossed"))
    if last and last.get("status") == "INVALID_CONSTANT_SERIES":
        status = "INVALID_CONSTANT_SERIES (no inference)"
    elif crossed and not last["envelope"]["checked"]:
        status = "EXPLORATORY_UNCHECKED (crossed, but too few formations to check the envelope)"
    elif crossed and last["envelope"]["breach"]:
        status = "EXPLORATORY_ENVELOPE_BREACHED (crossed, but the series is outside the validated envelope)"
    elif crossed and last["missing_share"] > MAX_MISSING_SHARE:
        status = "EXPLORATORY_COVERAGE (crossed, but too many planned formations lack a statistic)"
    elif crossed:
        status = "CONFIRMED_INFORMATION (not profit; no authority)"
    elif len(done) < len(looks):
        status = "CONTINUE"
    else:
        status = "NOT_CONFIRMED_AT_FINAL_LOOK"
    return {"looks_done": done, "planned": list(looks), "alpha": alpha, "m": m, "constant": c,
            "calibration": calibration, "statistic": statistic, "confirmed": status.startswith("CONFIRMED_INFORMATION"),
            "formations_seen": len(raw), "formations_with_statistic": len(x), "status": status}
