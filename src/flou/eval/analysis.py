"""Analyse des résultats : enregistrements à plat, réponses descriptives aux questions 1 à 4, tables.

Entrée : le dossier des runs (spec.json, eval.json, compute.json par run). Sortie : un dictionnaire de réponses
(JSON), des tables CSV/Markdown et des figures. NumPy, SciPy et, pour les figures, matplotlib : l'analyse se teste
sans PyTorch sur des résultats simulés.

Chaque question donne des blocs descriptifs : les valeurs par graine, leur moyenne, leur écart-type et l'intervalle
de Student de la moyenne (`stats.describe`), et pour une comparaison l'écart entre deux conditions avec son
intervalle (`stats.diff_ci` : Welch entre familles, apparié quand les mêmes réseaux sont mesurés deux fois). Aucun
statut ni seuil de décision : avec trois graines, c'est au lecteur de juger l'écart à la largeur de l'intervalle.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

from . import stats as S

FAMILY_ORDER = ("regression", "diffusion", "tokens", "oracle")
FAMILY_LABEL = {"regression": "A. Régression", "diffusion": "B. Diffusion (EDM)", "tokens": "C. Jetons",
                "oracle": "Régresseur oracle"}


# ---------------------------------------------------------------------------------------
# Lecture
# ---------------------------------------------------------------------------------------
def _get(d: dict, *keys, default=np.nan):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


def flatten_run(ev: dict, compute: dict | None = None) -> list[dict]:
    """Un enregistrement par variante d'échantillonnage d'un run."""
    spec = ev["spec"]
    recs = []
    for v in ev["variants"]:
        s = v["summary"]
        ro = v.get("rollout") or {}
        rail = s.get("rail") or {}
        name = v["variant"]
        n_steps = int(name.split("=")[1]) if name.startswith("n=") else None
        recs.append({
            "run_id": ev["run_id"], "group": spec["group"], "family": spec["family"], "p": spec["p"],
            "seed": spec["seed"], "K": spec.get("K"), "grid": spec.get("grid", 8), "variant": name, "n_steps": n_steps,
            "images_seen": spec.get("steps", 0) * spec.get("batch_size", 0),
            "n": s["n"], "blur": s["blur"]["value"], "blur_lo": s["blur"]["ci_lo"], "blur_hi": s["blur"]["ci_hi"],
            "sharp": s["sharp"]["value"], "other": s["other"]["value"],
            "p_hat": s["p_hat"]["value"], "p_hat_n": s["p_hat"]["n"], "p_hat_lo": s["p_hat"]["ci_lo"],
            "p_hat_hi": s["p_hat"]["ci_hi"], "p_abs_err": s["p_abs_err"], "alpha_mean": s["alpha_mean"],
            "rail_blur": _get(rail, "blur", "value"), "rail_other": _get(rail, "other", "value"),
            "rail_sharp": _get(rail, "sharp", "value"), "rail_p_hat": _get(rail, "p_hat", "value"),
            "recall": s["recall"]["value"], "recall_lo": s["recall"]["ci_lo"], "recall_hi": s["recall"]["ci_hi"],
            "hallucination": s["hallucination"]["value"],
            "ratio_expected": s["mse"]["ratio_expected"], "ratio_realized": s["mse"]["ratio_realized"],
            "bayes_floor": s["mse"]["bayes_floor"], "mse_per_pixel": s["mse"]["per_pixel_realized"],
            "off_palette": s["off_palette"], "block_excess": s["block_edge_excess"] - s["block_edge_excess_truth"],
            "track_h1": _first(ro.get("track_ok")), "track_last": _last(ro.get("track_ok")),
            "gem_last": _last(ro.get("gem_recall")), "mse_static_last": _last(ro.get("mse_static")),
            "track_curve": ro.get("track_ok"), "recall_curve": ro.get("gem_recall"),
            "leak_z": _get(v, "controle_plancher", "leak_z"),
            "vq_recall": _get(ev, "vq", "gem_recall"), "vq_mse": _get(ev, "vq", "recon_mse"),
            "perplexity": _get(ev, "vq", "perplexity_ema"),
            "gpu_hours": _get(compute or {}, "gpu_hours"), "params": _get(compute or {}, "parameters"),
        })
    return recs


def _first(x):
    return x[0] if x else np.nan


def _last(x):
    return x[-1] if x else np.nan


def load_records(runs_dir: str | Path) -> list[dict]:
    recs = []
    for d in sorted(Path(runs_dir).iterdir()):
        f = d / "eval.json"
        if not f.exists():
            continue
        comp = d / "compute.json"
        recs += flatten_run(json.loads(f.read_text(encoding="utf-8")),
                            json.loads(comp.read_text(encoding="utf-8")) if comp.exists() else None)
    return recs


def select(recs: list[dict], **kw) -> list[dict]:
    def ok(r):
        for k, v in kw.items():
            if isinstance(v, float):
                if not (r.get(k) is not None and abs(r[k] - v) < 1e-9):
                    return False
            elif r.get(k) != v:
                return False
        return True
    return [r for r in recs if ok(r)]


def by_seed(recs: list[dict], key: str) -> dict[int, float]:
    return {r["seed"]: r[key] for r in recs}


def _spearman(x, y) -> float:
    """Corrélation de rang ; nan si l'une des séries est constante (indéfinie, sans avertissement)."""
    from scipy.stats import spearmanr
    if len(set(np.round(x, 12))) < 2 or len(set(np.round(y, 12))) < 2:
        return float("nan")
    return float(spearmanr(x, y).statistic)


def _pts(recs: list[dict], key: str) -> list[float]:
    return [float(r[key]) for r in sorted(recs, key=lambda r: r["seed"])]


def manque(raison: str) -> dict:
    """Bloc d'une question qu'on ne peut pas décrire faute de runs."""
    return {"manque": raison}


def decrire(recs: list[dict], key: str) -> dict:
    """Valeurs par graine (triées par graine), moyenne, écart-type et IC à 95 % de la moyenne."""
    d = S.describe(_pts(recs, key))
    d["graines"] = [r["seed"] for r in sorted(recs, key=lambda r: r["seed"])]
    return d


def ecart(a: list[dict], b: list[dict], key: str, paired: bool = False) -> dict | None:
    """Écart moyen a - b et son IC à 95 % (Welch, ou apparié par graine) ; None s'il manque des graines."""
    if paired:
        sa, sb = by_seed(a, key), by_seed(b, key)
        seeds = sorted(set(sa) & set(sb))
        if len(seeds) < 2:
            return None
        return S.diff_ci([sa[s] for s in seeds], [sb[s] for s in seeds], paired=True).as_dict()
    if len(a) < 2 or len(b) < 2:
        return None
    return S.diff_ci(_pts(a, key), _pts(b, key)).as_dict()


def _proportions(recs: list[dict], key: str = "p_hat") -> list[dict]:
    """p̂ de chaque graine avec son intervalle de Clopper-Pearson et le nombre d'images nettes."""
    return [{"graine": r["seed"], "valeur": r[key], "ic95": [r[f"{key}_lo"], r[f"{key}_hi"]], "images_nettes": r[f"{key}_n"]}
            for r in sorted(recs, key=lambda r: r["seed"])]


def delta_rms(rec: dict) -> float:
    """Distance quadratique moyenne ‖A − B‖ entre les deux futurs, à l'échelle du réseau (pixels de −1 à 1).

    Elle se déduit du plancher de Bayes enregistré par l'évaluation : plancher = p(1−p)·E‖A − B‖² sur l'échelle
    0–1, et passer à l'échelle −1–1 double les distances."""
    p = rec["p"]
    return 2.0 * math.sqrt(rec["bayes_floor"] / (p * (1 - p)))


def reference_euler_1d(p: float, ns=(3, 5, 20), delta: float = 15.2, n_samples: int = 400_000) -> dict:
    """p̂ d'un débruiteur EXACT échantillonné par Euler, dans le cas jouet à une dimension (A = 1, B = 0).

    Le calendrier de bruit du réseau (σmax = 80) est ramené à l'échelle du jouet en divisant par la distance δ
    entre les deux futurs : σmax = 80/δ. La référence mesure le seul biais de discrétisation de l'échantillonneur."""
    from ..models import edm_math as E
    out = {"delta": delta, "sigma_max_jouet": E.SIGMA_MAX / delta}
    out["p_hat_par_n"] = {f"n={n}": float(E.toy_p_hat(E.euler_sample_toy(p, n, n_samples, sigma_max=E.SIGMA_MAX / delta))[0])
                          for n in ns}
    return out


def couverture_sigma(images_seen: int, seuils=(5.0, 20.0, 80.0)) -> dict:
    """Nombre d'exemples d'entraînement attendus au-dessus de chaque niveau de bruit, pour la loi log-normale
    d'EDM, ln σ ~ N(P_MEAN, P_STD²). C'est une espérance : le tirage effectif n'a pas été enregistré."""
    from scipy.stats import norm
    from ..models import edm_math as E
    return {"exemples": int(images_seen), "p_mean": E.P_MEAN, "p_std": E.P_STD,
            "au_dessus": {f"{s:g}": float(images_seen * norm.sf((math.log(s) - E.P_MEAN) / E.P_STD)) for s in seuils}}


# ---------------------------------------------------------------------------------------
# Réponses aux questions 1 à 4 et contrôles
# ---------------------------------------------------------------------------------------
def _controle_flou(sel: list[dict]) -> dict | None:
    if not sel:
        return None
    r = sel[0]
    return {"run": r["run_id"], "flou": r["blur"], "ic95": [r["blur_lo"], r["blur_hi"]], "nettes": r["sharp"],
            "autre": r["other"], "rail_flou": r["rail_blur"], "rail_autre": r["rail_other"], "rappel": r["recall"]}


def reponses(recs: list[dict], instrument: dict | None = None, p_core: float = 0.3,
             with_reference: bool = True) -> dict:
    """Blocs descriptifs des contrôles et des questions 1 à 4. `with_reference=False` saute la simulation du
    débruiteur exact (quelques secondes), inutile dans les tests rapides."""
    out: dict[str, dict] = {}

    # --- contrôle de l'instrument, sans entraînement
    if instrument is None:
        out["controle_instrument"] = manque("instrument.json absent : lancer scripts/validate_instrument.py")
    else:
        h = instrument["controle_instrument"]
        out["controle_instrument"] = {
            "erreur_moyenne_alpha": h["alpha_mae_mix"], "pures_bien_classees": h["pure_ok"],
            "melanges_hors_autre": h.get("mix_not_other"), "images_cassees_en_autre": h.get("broken_flagged_other"),
            "rho_max": instrument["rho_max"], "bruit": instrument["noise_sigma"],
            "sensibilite_rho_max": {k: {"rho_max": v["rho_max"], "pures_bien_classees": v["pure_ok"]}
                                    for k, v in instrument.get("sensitivity", {}).items()}}

    reg = select(recs, group="core", family="regression", p=p_core)
    dif = {n: select(recs, group="core", family="diffusion", p=p_core, n_steps=n) for n in (1, 3, 5, 20)}
    tok = {K: select(recs, family="tokens", K=K, p=p_core, grid=8, group="core" if K == 256 else "k_axis")
           for K in (64, 256, 1024)}

    # --- contrôles entraînés
    if reg:
        out["controle_regression_plancher"] = {
            "rapport_en_esperance": decrire(reg, "ratio_expected"), "rapport_contre_image_tiree": decrire(reg, "ratio_realized"),
            "leak_z_par_graine": _pts(reg, "leak_z"),
            "lecture": "rapport proche de 1 : régression au plancher ; leak_z grand et positif : la branche fuiterait dans l'entrée"}
    else:
        out["controle_regression_plancher"] = manque("pas de régression du cœur")
    out["controle_oracle"] = _controle_flou(select(recs, group="control", family="oracle")) or manque("run oracle manquant")
    p0 = {"regression": _controle_flou(select(recs, group="control", family="regression", p=0.0))}
    for n in (1, 3):
        p0[f"diffusion_n{n}"] = _controle_flou(select(recs, group="control", family="diffusion", p=0.0, n_steps=n))
    out["controle_p0"] = {k: v for k, v in p0.items() if v} or manque("runs à p = 0 manquants")

    # --- Q1 : la régression dessine-t-elle le mélange, les générateurs tranchent-ils ?
    if reg and dif[3]:
        q1 = {"regression": {"flou": decrire(reg, "blur"), "nettes": decrire(reg, "sharp"), "autre": decrire(reg, "other"),
                             "alpha_moyen": decrire(reg, "alpha_mean"), "mse_sur_plancher": decrire(reg, "ratio_expected")},
              "diffusion_n3": {"flou": decrire(dif[3], "blur"), "nettes": decrire(dif[3], "sharp"),
                               "autre": decrire(dif[3], "other"), "mse_sur_plancher": decrire(dif[3], "ratio_expected")}}
        if tok[256]:
            q1["jetons_K256"] = {"flou": decrire(tok[256], "blur"), "nettes": decrire(tok[256], "sharp"),
                                 "autre": decrire(tok[256], "other"), "rail_autre": decrire(tok[256], "rail_other"),
                                 "mse_sur_plancher": decrire(tok[256], "ratio_expected")}
        q1["ecart_flou_regression_moins_diffusion_n3"] = ecart(reg, dif[3], "blur")
        out["q1_flou"] = q1
    else:
        out["q1_flou"] = manque("runs du cœur manquants")

    # --- Q2 : un seul pas de diffusion
    if dif[1] and dif[3]:
        q2 = {"par_n": {}}
        for n, rr in dif.items():
            if rr:
                q2["par_n"][f"n={n}"] = {
                    "image_entiere": {"flou": decrire(rr, "blur"), "nettes": decrire(rr, "sharp"), "autre": decrire(rr, "other")},
                    "rail": {"flou": decrire(rr, "rail_blur"), "nettes": decrire(rr, "rail_sharp"), "autre": decrire(rr, "rail_other")},
                    "mse_sur_plancher": decrire(rr, "ratio_expected")}
        q2["ecart_flou_n1_moins_n3"] = {"image_entiere": ecart(dif[1], dif[3], "blur", paired=True),
                                        "rail": ecart(dif[1], dif[3], "rail_blur", paired=True)}
        q2["couverture_sigma_entrainement"] = couverture_sigma(dif[1][0]["images_seen"])
        out["q2_pas"] = q2
    else:
        out["q2_pas"] = manque("diffusion du cœur non évaluée à n = 1 et n = 3")

    # --- Q3 : calibration des images nettes
    if dif[3]:
        q3 = {"p": p_core, "par_n": {}}
        for n in (3, 5, 20):
            if dif[n]:
                q3["par_n"][f"n={n}"] = {"p_hat": decrire(dif[n], "p_hat"), "p_hat_par_graine": _proportions(dif[n]),
                                         "ecart_a_p_par_graine": [r["p_hat"] - p_core for r in sorted(dif[n], key=lambda r: r["seed"])]}
        axe = {}
        for p in sorted({r["p"] for r in recs if r["group"] == "p_axis"} | {p_core}):
            grp = "p_axis" if abs(p - p_core) > 1e-9 else "core"
            for fam in ("diffusion", "tokens"):
                rr = [r for r in select(recs, family=fam, p=p, group=grp) if r["seed"] == 0]
                if fam == "tokens":
                    rr = [r for r in rr if r["K"] == 256 and r["grid"] == 8]
                for r in rr:
                    cle = f"diffusion_{r['variant']}" if fam == "diffusion" else "jetons_K256"
                    if fam == "diffusion" and r["n_steps"] == 1:
                        continue
                    axe.setdefault(f"p={p:g}", {})[cle] = {"valeur": r["p_hat"], "ic95": [r["p_hat_lo"], r["p_hat_hi"]],
                                                           "images_nettes": r["p_hat_n"]}
        q3["axe_p_graine_0"] = axe
        if with_reference:
            q3["reference_debruiteur_exact_1d"] = reference_euler_1d(p_core, delta=float(np.mean([delta_rms(r) for r in dif[3]])))
        out["q3_calibration"] = q3
    else:
        out["q3_calibration"] = manque("pas de diffusion à n = 3")

    # --- Q4 : taille du dictionnaire des jetons
    if len(tok[64]) >= 2 and len(tok[1024]) >= 2:
        cles = {"rappel": "recall", "rappel_vqvae_seul": "vq_recall", "autre": "other", "rail_autre": "rail_other",
                "nettes": "sharp", "mse_sur_plancher": "ratio_expected", "suivi_16": "track_last"}
        q4 = {"par_K": {f"K={K}": {c: decrire(rr, k) for c, k in cles.items()} for K, rr in tok.items() if rr}}
        grille = select(recs, family="tokens", K=256, p=p_core, grid=16)
        if grille:
            q4["grille_16x16_K256"] = {c: decrire(grille, k) for c, k in cles.items()}
        q4["ecart_K64_moins_K1024"] = {c: ecart(tok[64], tok[1024], k) for c, k in cles.items() if c != "rappel_vqvae_seul"}
        q4["rappel_par_modele"] = rappel_par_modele(recs, p_core)
        out["q4_dictionnaire"] = q4
    else:
        out["q4_dictionnaire"] = manque("moins de 2 graines à K = 64 ou à K = 1024")

    # --- annexe de Q4 : prédire le suivi à 16 pas à partir de mesures à un pas (modèles à jetons, exploratoire)
    pts = [r for r in recs if r["family"] == "tokens" and abs(r["p"] - p_core) < 1e-9 and r["grid"] == 8
           and r["group"] in ("core", "k_axis") and not np.isnan(r["track_last"])]
    if len(pts) >= 4:
        q = [r["track_last"] for r in pts]
        out["q4_annexe_suivi_16"] = {
            "n_points": len(pts), "spearman_rappel_suivi16": _spearman([r["recall"] for r in pts], q),
            "spearman_mse_suivi16": _spearman([r["mse_per_pixel"] for r in pts], q),
            "points": [{"K": r["K"], "graine": r["seed"], "rappel": r["recall"], "mse": r["mse_per_pixel"],
                        "suivi16": r["track_last"]} for r in pts]}
    return out


def rappel_par_modele(recs: list[dict], p: float = 0.3) -> dict:
    """Rappel du petit objet, moyenne et étendue par modèle à p donné : la mesure sature-t-elle pour tous ?"""
    out = {}
    for r in recs:
        if abs(r["p"] - p) > 1e-9 or r["group"] not in ("core", "k_axis", "control", "grid"):
            continue
        lab = FAMILY_LABEL[r["family"]] + (f" {r['variant']}" if r["family"] == "diffusion" else "") + \
            (f" K={r['K']}" + (f" grille {r['grid']}" if r["grid"] != 8 else "") if r["family"] == "tokens" else "")
        out.setdefault(lab, []).append(r["recall"])
    return {k: {"min": float(min(v)), "max": float(max(v)), "moyenne": float(np.mean(v)), "n": len(v)} for k, v in out.items()}


def statistiques(n: int = 3) -> dict:
    """Ce que valent les intervalles à n graines : quantile de Student et puissance d'une comparaison n contre n."""
    return {"graines": n, "t_student": S.t_crit(n - 1), "ddl": n - 1,
            "puissance_t_non_apparie": {f"ecart_{d:g}_ecarts_types": S.power_unpaired(d, n, n) for d in (1, 2, 3)}}


# ---------------------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------------------
def _mean(recs: list[dict], key: str) -> float:
    v = [r[key] for r in recs if r[key] is not None and not (isinstance(r[key], float) and np.isnan(r[key]))]
    return float(np.mean(v)) if v else float("nan")


def model_error_table(recs: list[dict], p: float = 0.3) -> list[dict]:
    """Table modèle x type d'erreur, moyennes sur les graines du cœur ou de l'axe K.

    flou ; effondrement de mode (p̂ à moins de 0,02 de 0 ou de 1 alors que 0 < p < 1) ; autre (image hors du segment) ;
    perte du petit objet (1 - rappel) ; accumulation d'erreur (chute du suivi entre le pas 1 et le pas 16) ;
    artefacts (excès de discontinuité aux frontières de blocs, part de pixels hors palette)."""
    rows = []
    groups: dict[str, list[dict]] = {}
    for r in recs:
        if abs(r["p"] - p) > 1e-9 or r["group"] not in ("core", "k_axis", "control", "grid"):
            continue
        if r["group"] == "control" and r["family"] != "oracle":
            continue
        label = FAMILY_LABEL[r["family"]]
        if r["family"] == "diffusion":
            label += f" n={r['n_steps']}"
        if r["family"] == "tokens":
            label += f" K={r['K']}" + (f" grille {r['grid']}" if r["grid"] != 8 else "")
        groups.setdefault(label, []).append(r)
    for label, rr in groups.items():
        collapse = [(not np.isnan(r["p_hat"])) and (r["p_hat"] < 0.02 or r["p_hat"] > 0.98) and 0 < r["p"] < 1 for r in rr]
        rows.append({"modèle": label, "graines": len(rr), "flou": _mean(rr, "blur"), "autre": _mean(rr, "other"),
                     "effondrement_de_mode": float(np.mean(collapse)), "perte_petit_objet": 1 - _mean(rr, "recall"),
                     "chute_du_suivi_1_16": _mean(rr, "track_h1") - _mean(rr, "track_last"),
                     "excès_blocs": _mean(rr, "block_excess"), "hors_palette": _mean(rr, "off_palette"),
                     "mse_sur_plancher": _mean(rr, "ratio_expected"), "heures_gpu": _mean(rr, "gpu_hours")})
    order = {"A": 0, "B": 1, "C": 2, "R": 3}
    rows.sort(key=lambda r: (order.get(r["modèle"][0], 9), r["modèle"]))
    return rows


def write_csv(rows: list[dict], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return path
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return path


def markdown_table(rows: list[dict], digits: int = 3) -> str:
    if not rows:
        return "(vide)\n"
    cols = list(rows[0])
    fmt = lambda v: f"{v:.{digits}f}" if isinstance(v, float) else str(v)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(fmt(r[c]) for c in cols) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def compute_report(recs: list[dict]) -> list[dict]:
    """Heures de GPU réellement consommées, par run (une ligne par run : les variantes d'échantillonnage
    partagent le même entraînement)."""
    seen, rows = set(), []
    for r in recs:
        if r["run_id"] in seen:
            continue
        seen.add(r["run_id"])
        rows.append({"run": r["run_id"], "groupe": r["group"], "paramètres": r["params"], "heures_gpu": r["gpu_hours"]})
    return rows


def calibration_by_n(recs: list[dict], p: float = 0.3) -> list[dict]:
    rows = []
    for n in sorted({r["n_steps"] for r in recs if r["family"] == "diffusion" and r["n_steps"]}):
        rr = select(recs, family="diffusion", group="core", p=p, n_steps=n)
        if rr:
            rows.append({"n": n, "graines": len(rr), "p_hat_moyen": _mean(rr, "p_hat"),
                         "erreur_absolue_moyenne": _mean(rr, "p_abs_err"), "flou": _mean(rr, "blur"),
                         "nettes": _mean(rr, "sharp")})
    return rows
