"""Card-free paired-block statistics for the KAB01 lab harness.

Coverage confidence and binomial AA tail adequacy are explicit; blocks, rather
than launches, are the independent units. No hardware or artifact I/O.
"""
import math
import random

BLOCK_ORDERS = ("AA", "AB", "BA", "ABBA", "BAAB")
_WINDOW_PAIRS = {
    "AA": ((0, 1),),
    "AB": ((0, 1),),
    "BA": ((1, 0),),
    "ABBA": ((0, 1), (3, 2)),
    "BAAB": ((1, 0), (2, 3)),
}


def block_windows(order, times):
    """Validate a repeated block order and return per-block signed log(tB/tA) pairs.

    order must be an exact repetition of one of BLOCK_ORDERS; for AA the pair
    is (tA1, tA2) so dAA = log(tA2/tA1) per the calibration contract. Each
    4-window (ABBA/BAAB) contributes two pairs in first-occurrence order.
    """
    if order not in _WINDOW_PAIRS:
        raise ValueError("block order must be one of " + ", ".join(BLOCK_ORDERS))
    width = len(order)
    if not times or len(times) % width:
        raise ValueError("times must fill a whole number of " + order + " blocks")
    for value in times:
        if not (isinstance(value, (int, float)) and not isinstance(value, bool)
                and math.isfinite(value) and value > 0):
            raise ValueError("block times must be positive finite numbers")
    blocks = []
    for start in range(0, len(times), width):
        pairs = []
        for a_pos, b_pos in _WINDOW_PAIRS[order]:
            pairs.append(math.log(float(times[start + b_pos])
                                  / float(times[start + a_pos])))
        blocks.append(pairs)
    return blocks


def _shuffle_trend_pvalue(values, seed, iterations):
    """Two-sided permutation p-value of a signed linear trend across blocks."""
    n = len(values)
    x_mean = (n - 1) / 2

    def slope(ys):
        y_mean = sum(ys) / n
        denominator = sum((x - x_mean) ** 2 for x in range(n))
        return (sum((x - x_mean) * (y - y_mean) for x, y in enumerate(ys))
                / denominator)

    observed = abs(slope(values))
    rng = random.Random(seed)
    hits = 0
    for _ in range(iterations):
        shuffled = list(values)
        rng.shuffle(shuffled)
        hits += abs(slope(shuffled)) >= observed
    return (hits + 1) / (iterations + 1)


def _binom_cdf_le(k, n, p):
    """P(Binomial(n, p) <= k), exact over all n+1 terms."""
    return sum(math.comb(n, i) * p ** i * (1.0 - p) ** (n - i) for i in range(k + 1))


def _aa_bound_rank(n, quantile, confidence):
    """Smallest rank k (1-based, ascending |dAA|) with coverage >= confidence.

    The k-th order statistic X_(k) is an upper bound for the population
    `quantile` quantile exactly when fewer than k of the n blocks fall below
    it: P = P(Bin(n, quantile) <= k-1). The sample maximum (k = n) supports
    1 - quantile**n, so a resampling procedure can never do better: when no
    rank reaches `confidence` the sample is underpowered and (None, the
    maximum supported coverage) is returned.
    """
    for k in range(1, n + 1):
        coverage = _binom_cdf_le(k - 1, n, quantile)
        if coverage >= confidence:
            return k, coverage
    return None, _binom_cdf_le(n - 1, n, quantile)


def _bootstrap_mean_bounds(values, confidence, seed, iterations):
    """Paired one-sided confidence bounds on the mean of block estimates.

    `confidence` C is the COVERAGE confidence of each bound: with alpha = 1 - C
    the lower bound is the alpha quantile and the upper bound the C quantile
    of the bootstrap distribution of block-mean estimates. Hence lower <=
    upper and a higher C widens both; C < 0.5 is refused because the two
    one-sided bounds then cross on non-constant data.
    """
    if not (isinstance(confidence, (int, float)) and not isinstance(confidence, bool)
            and 0.5 <= confidence < 1):
        raise ValueError("confidence must be in [0.5,1) for paired one-sided bounds")
    n = len(values)
    alpha = 1.0 - confidence
    rng = random.Random(seed)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n
                   for _ in range(iterations))

    def order_stat(p):
        index = min(len(means) - 1, max(0, math.ceil(p * len(means)) - 1))
        return means[index]

    lower, upper = order_stat(alpha), order_stat(confidence)
    if lower > upper:
        raise ValueError("bootstrap bounds crossed (lower > upper); outside the "
                         "registered confidence contract")
    return lower, upper


def _check_levels(quantile, confidence, drift_alpha, seed, iterations):
    for name, value in (("quantile", quantile), ("confidence", confidence),
                        ("drift-alpha", drift_alpha)):
        if not (isinstance(value, (int, float)) and not isinstance(value, bool)
                and 0 < value < 1):
            raise ValueError(name + " must be in (0,1)")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if not isinstance(iterations, int) or isinstance(iterations, bool) or iterations < 2:
        raise ValueError("iterations must be an integer >= 2")


def aa_calibration(order, times, quantile, confidence, drift_alpha, seed, iterations,
                   max_x_log):
    """Freeze the A/A-derived noninferiority bound x_log for one case.

    x_log is the EXACT binomial order statistic (_aa_bound_rank): the
    smallest rank whose ascending |dAA| order statistic covers the population
    `quantile` with at least the per-cell `confidence`; the supported rank and
    achieved coverage are recorded. A nonparametric bootstrap of the tail
    cannot exceed the sample maximum's coverage (1 - quantile**n), so no
    resampling is used here.

    Status: ok; drift (signed trend across the within-pair A/A log ratios
    dAA, permutation test -- a drifting within-pair ratio is rejected, never
    averaged away); underpowered (the sample cannot support the registered
    coverage); resolution-unbounded (the supported bound exceeds the
    registered measurement-resolution ceiling max_x_log -- noise above an
    approved resolution is inconclusive, never a pass, and x is never
    inflated to admit B).

    Scope of the drift check (independent review r14): it is a test on dAA =
    log(tA2/tA1) per block, so it sees a trend in the WITHIN-pair ratio and
    NOT a common-mode baseline shift -- doubling BOTH A windows of every
    block (thermal drift, a warming card) leaves every dAA at zero and this
    returns status ok with x_log=0. This function therefore does not by
    itself establish drift-safety: nothing in this tool collects the
    chronological baseline/thermal-strata evidence a drift-safe claim
    requires, so a bound frozen here must not be described as drift-safe
    until such evidence is gathered alongside the AA blocks by the caller.
    """
    _check_levels(quantile, confidence, drift_alpha, seed, iterations)
    if not (isinstance(max_x_log, (int, float)) and not isinstance(max_x_log, bool)
            and math.isfinite(max_x_log) and max_x_log > 0):
        raise ValueError("max-x-log must be a finite positive number")
    blocks = block_windows(order, times)
    daa = [pair[0] for pair in blocks]
    n = len(daa)
    receipt = dict(order=order, n=n, quantile=quantile, confidence=confidence,
                   drift_alpha=drift_alpha, seed=seed, iterations=iterations,
                   max_x_log=max_x_log, x_log_rank=None, coverage_achieved=None,
                   method="exact binomial order-statistic bound over AA blocks")
    if n < 2:
        receipt.update(status="underpowered", x_log=None,
                       reason="at least 2 independent AA blocks are required, got "
                              + str(n))
        return receipt
    rank, coverage = _aa_bound_rank(n, quantile, confidence)
    if rank is None:
        receipt.update(status="underpowered", x_log=None,
                       coverage_achieved=coverage,
                       reason="n=" + str(n) + " AA blocks cannot place the upper "
                              + str(1.0 - quantile)
                              + " tail at confidence " + str(confidence)
                              + " (best supported coverage at the sample maximum: "
                              + str(coverage) + ")")
        return receipt
    receipt["coverage_achieved"] = coverage
    p_value = _shuffle_trend_pvalue(daa, seed + 1, iterations)
    receipt["trend_pvalue"] = p_value
    if p_value <= drift_alpha:
        receipt.update(status="drift", x_log=None,
                       reason="signed trend in dAA across AA blocks "
                              "(permutation p-value " + str(p_value) + ")")
        return receipt
    x_log = sorted(abs(x) for x in daa)[rank - 1]
    if x_log > max_x_log:
        receipt.update(status="resolution-unbounded", x_log=None, x_log_rank=rank,
                       reason="supported bound " + str(x_log) + " exceeds the "
                              "registered resolution ceiling max-x-log "
                              + str(max_x_log) + "; noise above approved "
                              "resolution is inconclusive")
        return receipt
    receipt.update(status="ok", x_log=x_log, x_log_rank=rank,
                   mean_abs_daa=sum(abs(x) for x in daa) / n)
    return receipt


def paired_verdict(aa_receipt, order, times, confidence, seed, iterations):
    """Paired-block A/B verdict for one case against a frozen A/A bound.

    d = log(tB/tA) per pair; the block estimate is the mean of its pairs and
    the bounds bootstrap blocks, not launches. `confidence` is the per-cell
    coverage (familywise-adjusted by the caller). Against the frozen bound
    x_log: regression when the lower bound L exceeds x_log; improvement when
    the upper bound U is below -x_log; noninferior when U <= x_log (the
    one-sided noninferiority claim); otherwise inconclusive -- the interval
    straddles the margin. Lack of a demonstrated difference is NOT
    equivalence: only U <= x_log licenses the noninferiority claim.
    """
    if not isinstance(aa_receipt, dict) or aa_receipt.get("status") != "ok":
        status = (aa_receipt or {}).get("status", "inconclusive")
        return dict(status=status, x_log=None,
                    reason=(aa_receipt or {}).get("reason")
                           or "A/A calibration is not ok")
    x_log = aa_receipt["x_log"]
    blocks = block_windows(order, times)
    means = [sum(pair) / len(pair) for pair in blocks]
    if len(means) < 2:
        return dict(status="underpowered", x_log=x_log,
                    reason="at least 2 paired AB blocks are required for a bound, "
                           "got " + str(len(means)))
    lower, upper = _bootstrap_mean_bounds(means, confidence, seed, iterations)
    point = sum(means) / len(means)
    if lower > x_log:
        status = "regression"
    elif upper < -x_log:
        status = "improvement"
    elif upper <= x_log:
        status = "noninferior"
    else:
        status = "inconclusive"
    return dict(status=status, x_log=x_log, point=point, lower=lower,
                upper=upper, n_blocks=len(means), order=order,
                straddles_margin=(lower <= x_log < upper))


