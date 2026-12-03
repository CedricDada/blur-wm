"""Intervalles de confiance et puissance : les valeurs sont recalculées et comparées à SciPy ou à une simulation."""
import math

import numpy as np
import pytest

from flou.eval import stats as S


def test_student_quantiles_for_few_seeds():
    assert S.t_crit(2) == pytest.approx(4.303, abs=1e-3)
    assert S.t_crit(4) == pytest.approx(2.776, abs=1e-3)


def test_power_of_a_three_seed_comparison():
    got = [S.power_unpaired(d) for d in (1, 2, 2.3, 3)]
    assert got == pytest.approx([0.16, 0.46, 0.57, 0.78], abs=0.01)


def test_binomial_table_and_required_n():
    assert S.wald_half_width(0.5, 1000) == pytest.approx(0.031, abs=0.0005)
    assert S.wald_half_width(0.5, 5000) == pytest.approx(0.014, abs=0.0005)
    assert S.wald_half_width(0.3, 1000) == pytest.approx(0.028, abs=0.0005)
    assert S.wald_half_width(0.1, 1000) == pytest.approx(0.019, abs=0.0005)
    assert S.required_n(0.5, 0.02) == 2401
    assert S.required_n(0.3, 0.02) == 2017
    assert S.prob_error_exceeds(0.5, 1000, 0.05) == pytest.approx(0.0016, abs=0.0002)


def test_clopper_pearson_known_values_and_edges():
    lo, hi = S.clopper_pearson(15, 20)
    assert (round(lo, 2), round(hi, 2)) == (0.51, 0.91)
    assert S.clopper_pearson(0, 50)[0] == 0.0 and S.clopper_pearson(50, 50)[1] == 1.0
    lo, hi = S.clopper_pearson(0, 1000)
    assert hi == pytest.approx(1 - 0.025 ** (1 / 1000), rel=1e-6)   # forme fermée pour k = 0
    assert math.isnan(S.clopper_pearson(0, 0)[0])
    with pytest.raises(ValueError):
        S.clopper_pearson(5, 3)


def test_clopper_pearson_coverage_is_at_least_nominal():
    rng = np.random.default_rng(0)
    for p in (0.1, 0.5):
        k = rng.binomial(200, p, 3000)
        cover = np.mean([S.clopper_pearson(int(ki), 200)[0] <= p <= S.clopper_pearson(int(ki), 200)[1] for ki in k])
        assert cover >= 0.94   # l'intervalle exact est conservateur (≥ 95 % en théorie, bruit de simulation)


def test_wilson_close_to_exact_for_large_n():
    a, b = S.wilson_ci(300, 1000), S.clopper_pearson(300, 1000)
    assert a[0] == pytest.approx(b[0], abs=0.003) and a[1] == pytest.approx(b[1], abs=0.003)


def test_p_hat_uses_sharp_images_only():
    r = S.p_hat(30, 70)
    assert r.value == pytest.approx(0.3) and r.n == 100 and r.lo < 0.3 < r.hi
    assert math.isnan(S.p_hat(0, 0).value)


def test_describe_gives_per_seed_values_mean_and_student_interval():
    d = S.describe([0.327, 0.255, 0.358])
    assert d["par_graine"] == [0.327, 0.255, 0.358] and d["n"] == 3
    assert d["moyenne"] == pytest.approx(0.31333, abs=1e-5)
    half = 4.303 * np.std([0.327, 0.255, 0.358], ddof=1) / math.sqrt(3)
    assert d["ic95"] == pytest.approx([d["moyenne"] - half, d["moyenne"] + half], abs=1e-3)
    one = S.describe([0.5])
    assert one["moyenne"] == 0.5 and one["ic95"] is None and one["ecart_type"] is None
    assert S.describe([0.1, float("nan"), 0.3])["n"] == 2                 # NaN ignorés, mais gardés par graine


def test_welch_interval_matches_scipy():
    from scipy import stats
    a, b = [0.31, 0.35, 0.29], [0.52, 0.47, 0.60]
    r = S.diff_ci(a, b)
    ref = stats.ttest_ind(a, b, equal_var=False)
    assert r.method == "Welch"
    assert r.diff / r.se == pytest.approx(ref.statistic, rel=1e-9)
    ci = ref.confidence_interval(0.95)
    assert (r.lo, r.hi) == pytest.approx((ci.low, ci.high), rel=1e-9)


def test_paired_interval_matches_scipy():
    from scipy import stats
    a, b = [0.0, 0.0, 0.0], [0.044, 0.054, 0.037]
    r = S.diff_ci(a, b, paired=True)
    ref = stats.ttest_rel(a, b)
    ci = ref.confidence_interval(0.95)
    assert r.method == "apparié" and r.df == 2
    assert (r.lo, r.hi) == pytest.approx((ci.low, ci.high), rel=1e-9)


def test_welch_with_one_constant_group_reduces_to_the_other_mean():
    """Cas de la planification : 0,05 contact par partie pour les trois régressions, 0,10 / 0,15 / 0,00 pour la diffusion."""
    r = S.diff_ci([0.05, 0.05, 0.05], [0.10, 0.15, 0.00])
    assert r.df == pytest.approx(2.0)
    assert (r.lo, r.hi) == pytest.approx((-0.223, 0.156), abs=1e-3)
    both = S.diff_ci([1, 1, 1], [0, 0, 0])
    assert (both.diff, both.lo, both.hi) == (1.0, 1.0, 1.0)


def test_diff_ci_validation():
    with pytest.raises(ValueError):
        S.diff_ci([1.0], [1.0, 2.0])
    with pytest.raises(ValueError):
        S.diff_ci([1, 2, 3], [1, 2], paired=True)


def test_welch_interval_covers_the_true_difference():
    rng = np.random.default_rng(1)
    trials, hits = 3000, 0
    for _ in range(trials):
        r = S.diff_ci(rng.normal(1.0, 1.0, 3), rng.normal(0.0, 2.0, 3))
        hits += r.lo <= 1.0 <= r.hi
    assert hits / trials >= 0.93                                   # Welch est légèrement conservateur à 3 graines


def test_mean_ci_covers_the_true_mean():
    rng = np.random.default_rng(3)
    hits = 0
    for _ in range(3000):
        m, lo, hi = S.mean_ci(rng.normal(5, 2, 3))
        hits += lo <= 5 <= hi
    assert hits / 3000 == pytest.approx(0.95, abs=0.015)
