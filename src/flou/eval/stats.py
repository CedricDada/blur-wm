"""Statistiques du projet : intervalles de confiance, rien d'autre. SciPy pour les lois.

Deux sources de bruit, deux familles d'outils :

* bruit d'**échantillonnage** (2 000 images de test tirées d'un même réseau) : intervalles binomiaux sur une
  proportion (`clopper_pearson`, `wilson_ci`), et la taille de jeu de test qu'il faut pour une précision donnée
  (`wald_half_width`, `required_n`, `prob_error_exceeds`) ;
* bruit d'**entraînement** (3 graines par condition, parfois une seule) : description par graine (`describe`),
  intervalle de Student d'une moyenne (`mean_ci`) et d'un écart entre deux conditions (`diff_ci`, apparié ou de
  Welch), puissance d'une comparaison à trois graines (`power_unpaired`).

À trois graines, la loi de Student n'a que 2 degrés de liberté (t = 4,30 au lieu de 1,96) : les intervalles sont
larges, et un écart dont l'intervalle contient 0 n'est pas une absence d'écart. Les valeurs par graine sont donc
toujours rendues avec la moyenne.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import stats as st


# ---------------------------------------------------------------------------------------
# Proportions
# ---------------------------------------------------------------------------------------
def clopper_pearson(k: int, n: int, conf: float = 0.95) -> tuple[float, float]:
    """Intervalle exact (Clopper-Pearson) pour k succès sur n essais."""
    if n <= 0:
        return (float("nan"), float("nan"))
    if not 0 <= k <= n:
        raise ValueError("k doit être dans [0, n]")
    a = 1.0 - conf
    lo = 0.0 if k == 0 else st.beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else st.beta.ppf(1 - a / 2, k + 1, n - k)
    return float(lo), float(hi)


def wilson_ci(k: int, n: int, conf: float = 0.95) -> tuple[float, float]:
    """Intervalle de Wilson (approximation courante, meilleure que Wald aux petits effectifs)."""
    if n <= 0:
        return (float("nan"), float("nan"))
    z = st.norm.ppf(1 - (1 - conf) / 2)
    ph = k / n
    den = 1 + z * z / n
    centre = (ph + z * z / (2 * n)) / den
    half = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return centre - half, centre + half


def wald_half_width(p: float, n: int, conf: float = 0.95) -> float:
    """Demi-largeur de l'intervalle normal, 1,96·sqrt(p(1-p)/N)."""
    return float(st.norm.ppf(1 - (1 - conf) / 2) * math.sqrt(p * (1 - p) / n))


def required_n(p: float, half_width: float, conf: float = 0.95) -> int:
    """Plus petit N tel que la demi-largeur de l'intervalle normal soit au plus `half_width`."""
    z = st.norm.ppf(1 - (1 - conf) / 2)
    return int(math.ceil((z / half_width) ** 2 * p * (1 - p)))


def prob_error_exceeds(p: float, n: int, tol: float) -> float:
    """Pr(|p̂ - p| > tol) pour un modèle parfaitement calibré (approximation normale)."""
    sd = math.sqrt(p * (1 - p) / n)
    return float(2 * st.norm.sf(tol / sd))


@dataclass(frozen=True)
class Proportion:
    k: int
    n: int
    lo: float
    hi: float

    @property
    def value(self) -> float:
        return self.k / self.n if self.n else float("nan")

    def as_dict(self) -> dict:
        return {"k": self.k, "n": self.n, "value": self.value, "ci_lo": self.lo, "ci_hi": self.hi}


def proportion(k: int, n: int, conf: float = 0.95) -> Proportion:
    lo, hi = clopper_pearson(k, n, conf)
    return Proportion(int(k), int(n), lo, hi)


def p_hat(n_a: int, n_b: int, conf: float = 0.95) -> Proportion:
    """p̂ = N_A / (N_A + N_B), calculé sur les seules images nettes."""
    return proportion(n_a, n_a + n_b, conf)


# ---------------------------------------------------------------------------------------
# Peu de graines : description, moyenne, écart
# ---------------------------------------------------------------------------------------
def t_crit(df: float, conf: float = 0.95) -> float:
    """Quantile bilatéral de Student : 4,30 pour 2 degrés de liberté, 2,78 pour 4."""
    return float(st.t.ppf(1 - (1 - conf) / 2, df))


def _clean(x) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x[~np.isnan(x)]


def mean_ci(x, conf: float = 0.95) -> tuple[float, float, float]:
    """(moyenne, borne basse, borne haute) de l'intervalle de Student d'une moyenne sur les graines."""
    x = _clean(x)
    n = len(x)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    m = float(x.mean())
    if n < 2:
        return m, float("nan"), float("nan")
    h = t_crit(n - 1, conf) * float(x.std(ddof=1)) / math.sqrt(n)
    return m, m - h, m + h


def describe(x, conf: float = 0.95) -> dict:
    """Valeurs par graine, moyenne, écart-type et intervalle de Student de la moyenne (NaN ignorés).
    Avec une seule graine, l'écart-type et l'intervalle valent None."""
    vals = [float(v) for v in np.asarray(x, dtype=np.float64)]
    c = _clean(vals)
    m, lo, hi = mean_ci(c, conf)
    out = {"par_graine": vals, "n": int(len(c)), "moyenne": m,
           "ecart_type": float(c.std(ddof=1)) if len(c) > 1 else None,
           "ic95": [lo, hi] if len(c) > 1 else None}
    return out


@dataclass(frozen=True)
class Difference:
    """Écart entre deux conditions (moyenne de a moins moyenne de b) et son intervalle de confiance."""
    diff: float
    lo: float
    hi: float
    se: float
    df: float
    method: str            # « apparié » ou « Welch »
    n_a: int
    n_b: int

    def as_dict(self) -> dict:
        return {"ecart": self.diff, "ic95": [self.lo, self.hi], "erreur_type": self.se, "ddl": self.df,
                "methode": self.method, "n_a": self.n_a, "n_b": self.n_b}


def diff_ci(a, b, paired: bool = False, conf: float = 0.95) -> Difference:
    """Intervalle de confiance de mean(a) - mean(b).

    Apparié (les mêmes réseaux mesurés de deux façons, par exemple n = 1 et n = 3 pas) : Student sur les
    différences, n - 1 degrés de liberté. Sinon, Welch : chaque condition garde sa variance, et les degrés de
    liberté viennent de la formule de Welch-Satterthwaite. Quand une condition a une variance nulle, Welch se
    ramène à l'intervalle de l'autre moyenne, avec ses n - 1 degrés de liberté. Si les deux variances sont nulles,
    l'intervalle se réduit à l'écart observé.
    """
    a, b = _clean(a), _clean(b)
    if paired:
        if len(a) != len(b):
            raise ValueError("comparaison appariée : séries de même longueur")
        d = a - b
        n = len(d)
        if n < 2:
            raise ValueError("au moins 2 paires")
        diff, se, df = float(d.mean()), float(d.std(ddof=1)) / math.sqrt(n), float(n - 1)
        method = "apparié"
    else:
        na, nb = len(a), len(b)
        if na < 2 or nb < 2:
            raise ValueError("au moins 2 mesures par condition")
        va, vb = a.var(ddof=1) / na, b.var(ddof=1) / nb
        diff, se = float(a.mean() - b.mean()), float(math.sqrt(va + vb))
        if va + vb > 0:
            df = float((va + vb) ** 2 / ((va ** 2 / (na - 1) if va else 0.0) + (vb ** 2 / (nb - 1) if vb else 0.0)))
        else:
            df = float(na + nb - 2)
        method = "Welch"
    h = t_crit(df, conf) * se if se > 0 else 0.0
    return Difference(diff, diff - h, diff + h, se, df, method, len(a), len(b))


def power_unpaired(d: float, n1: int = 3, n2: int = 3, alpha: float = 0.05) -> float:
    """Probabilité qu'un test t non apparié au niveau `alpha` détecte un écart vrai de `d` écarts-types
    (loi de Student non centrée). À 3 graines contre 3 : 0,16 pour un écart de 1, 0,46 pour 2."""
    df = n1 + n2 - 2
    crit = t_crit(df, 1 - alpha)
    ncp = d / math.sqrt(1 / n1 + 1 / n2)
    return float(st.nct.sf(crit, df, ncp) + st.nct.cdf(-crit, df, ncp))
