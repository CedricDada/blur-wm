"""Analyse de l'extension « décision » : réponses descriptives à la question 5 et tables. NumPy et SciPy seulement.

Entrées, toutes facultatives (un bloc manquant est signalé comme tel) :
    decision_instrument.json   contrôles du lecteur de contact et du planificateur (scripts/validate_decision.py)
    runs/<run>/decision.json   estimation du risque de contact (scripts/evaluate_decision.py)
    runs/<run>/planning.json   score du planificateur dans le vrai jeu (scripts/evaluate_decision.py --level 2)

Ce qui est décrit, et les articles qui ont motivé chaque mesure :
    q5_risque          erreur |Ĉ - C*| de l'estimation du risque de contact, par famille, par lecteur (doux : affine en
                       l'image ; à seuil : oui ou non) et par horizon k. PETS (Chua et al., arXiv:1805.12114), sections
                       5.2 et 7.2 : propager l'espérance ou des tirages, et accumulation des biais le long d'un rollout.
    q5_planification   contacts et score par partie d'un planificateur qui imagine ses actions dans chaque modèle, et
                       corrélations de rang entre ce score et la qualité d'image. Lambert et al. (arXiv:2002.04523),
                       section 4.1 : de -0,06 à 0,59 chez eux, sur plus de 1 000 modèles ; ici 6 points seulement.
Comme pour les questions 1 à 4 : valeurs par graine, moyenne, IC à 95 %, et écart entre familles avec son IC de Welch.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import analysis as A

TITRES = {
    "controle_lecteur_contact": "Lecteur de contact sur de vraies images : retrouve-t-il l'événement du jeu ?",
    "controle_planificateur": "Planificateur avec le vrai jeu comme modèle",
    "q5_risque": "Le flou change-t-il l'estimation d'un risque de contact ?",
    "q5_planification": "Le flou change-t-il les contacts subis par un planificateur ?",
}

LIMITS = (
    "Extension « décision » : la récompense est lue dans les pixels (supposée connue), le planificateur est un tirage "
    "simple de suites d'actions ; un autre planificateur ou une récompense apprise pourraient changer les conclusions.",
    "Les corrélations entre score du planificateur et qualité d'image portent sur 6 points : Lambert et al. "
    "(arXiv:2002.04523) trouvent de -0,06 à 0,59 avec plus de 1 000 modèles. Sur si peu de points, elles indiquent un "
    "sens, rien de plus.",
)

MAIN_VARIANT = {"regression": "", "diffusion": "n=3", "tokens": "tau=1"}


# ---------------------------------------------------------------------------------------
# Lecture
# ---------------------------------------------------------------------------------------
def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def load_decision(runs_dir: str | Path) -> list[dict]:
    """Un enregistrement par (run, variante) : erreurs moyennes sur les états à risque ambigu, par lecteur et par k."""
    recs = []
    for d in sorted(Path(runs_dir).iterdir()):
        js = _read(d / "decision.json")
        if not js:
            continue
        spec = js["spec"]
        for v in js["variants"]:
            r = v["risk"]
            rec = {"run_id": js["run_id"], "group": spec["group"], "family": spec["family"], "p": spec["p"],
                   "seed": spec["seed"], "K": spec.get("K"), "variant": v["variant"], "m": r["m"], "ks": r["ks"]}
            for k in r["ks"]:
                row = r["per_k"][str(k)]
                rec[f"soft_k{k}"] = row["soft"]["amb"]["mean"]
                rec[f"hard_k{k}"] = row["hard"]["amb"]["mean"]
                rec[f"other_soft_k{k}"] = row["soft"]["other"]["mean"]
                rec[f"n_amb_k{k}"] = row["n_ambiguous"]
                rec[f"found_k{k}"] = row["agent_found"]
            recs.append(rec)
    return recs


def load_planning(runs_dir: str | Path) -> list[dict]:
    recs = []
    for d in sorted(Path(runs_dir).iterdir()):
        js = _read(d / "planning.json")
        if not js:
            continue
        spec = js["spec"]
        for v in js["variants"]:
            pl = v["play"]
            recs.append({"run_id": js["run_id"], "group": spec["group"], "family": spec["family"], "p": spec["p"],
                         "seed": spec["seed"], "K": spec.get("K"), "variant": v["variant"],
                         "score": pl["score"], "contacts": pl["contacts"], "pickups": pl["pickups"],
                         "n_games": pl["n_games"], "game_seed": pl.get("seed"), "reader": pl["config"]["reader"], "samples": pl["config"]["samples"],
                         "agent_lost": pl["agent_lost"], "seconds": pl.get("seconds", float("nan"))})
    return recs


def _core(recs: list[dict], family: str, p: float) -> list[dict]:
    return A.select(recs, group="core", family=family, p=p, variant=MAIN_VARIANT[family])


# ---------------------------------------------------------------------------------------
# Réponses
# ---------------------------------------------------------------------------------------
def _ecart(a: list[dict], b: list[dict], key: str) -> dict | None:
    return A.ecart(a, b, key) if len(a) >= 2 and len(b) >= 2 else None


def reponses(drecs: list[dict], precs: list[dict], instrument: dict | None = None,
             eval_recs: list[dict] | None = None, p_core: float = 0.3) -> dict:
    out: dict[str, dict] = {}
    why_inst = "decision_instrument.json absent : lancer scripts/validate_decision.py"

    # --- contrôles sans entraînement
    h = (instrument or {}).get("controle_lecteur_contact")
    out["controle_lecteur_contact"] = A.manque(why_inst) if not h else {
        "accord": h["agreement"], "images": h["n_images"], "contacts": h["n_contacts"],
        "erreur_max_lecteur_doux": h["soft_max_abs_err"], "horizon": h.get("horizon")}
    h = (instrument or {}).get("controle_planificateur")
    out["controle_planificateur"] = A.manque(why_inst + " (sans --no-planner)") if not h else {
        "parties": h["planner"]["n_games"], "contacts_par_partie": h["planner"]["contacts"], "score": h["planner"]["score"],
        "contacts_bot_aleatoire": h["random"]["contacts"], "score_bot_aleatoire": h["random"]["score"],
        "contacts_bot_expert": h["expert"]["contacts"], "score_bot_expert": h["expert"]["score"],
        "gain_sur_bot_aleatoire": h["gain_over_random"], "reglages": h["planner"]["config"]}

    # --- estimation du risque
    fams = {f: _core(drecs, f, p_core) for f in ("regression", "diffusion", "tokens")}
    reg, dif = fams["regression"], fams["diffusion"]
    if reg and dif and "soft_k1" in reg[0]:
        q = {}
        for lecteur, cle in (("lecteur_doux", "soft"), ("lecteur_seuil", "hard")):
            q[f"{lecteur}_k1"] = {f: A.decrire(rr, f"{cle}_k1") for f, rr in fams.items() if rr}
            q[f"{lecteur}_k1"]["ecart_regression_moins_diffusion_n3"] = _ecart(reg, dif, f"{cle}_k1")
        q["par_horizon"] = {f: {f"k={k}": {"doux": A.decrire(rr, f"soft_k{k}"), "seuil": A.decrire(rr, f"hard_k{k}")}
                                for k in rr[0]["ks"]} for f, rr in fams.items() if rr}
        q["ecart_doux_regression_moins_diffusion_n3_par_horizon"] = {
            f"k={k}": _ecart(reg, dif, f"soft_k{k}") for k in reg[0]["ks"]}
        q["etats_a_risque_ambigu"] = {f"k={k}": reg[0][f"n_amb_k{k}"] for k in reg[0]["ks"]}
        q["tirages_par_etat"] = {f: rr[0]["m"] for f, rr in fams.items() if rr}
        if instrument and instrument.get("expected"):
            q["references_sans_modele_appris"] = instrument["expected"]
        out["q5_risque"] = q
    else:
        out["q5_risque"] = A.manque("régression ou diffusion (n = 3) du cœur non évaluées sur le risque")

    # --- planification
    preg, pdif = _core(precs, "regression", p_core), _core(precs, "diffusion", p_core)
    if preg and pdif:
        q = {"parties_par_modele": preg[0]["n_games"], "lecteur": preg[0]["reader"],
             "memes_parties_pour_tous": len({r["game_seed"] for r in preg + pdif}) == 1,
             "contacts": {"regression": A.decrire(preg, "contacts"), "diffusion_n3": A.decrire(pdif, "contacts")},
             "score": {"regression": A.decrire(preg, "score"), "diffusion_n3": A.decrire(pdif, "score")},
             "ecart_contacts_regression_moins_diffusion_n3": _ecart(preg, pdif, "contacts"),
             "ecart_score_regression_moins_diffusion_n3": _ecart(preg, pdif, "score"),
             "un_contact_vaut": 1.0 / preg[0]["n_games"]}
        pts = []
        by_run = {(r["run_id"], r["variant"]): r for r in (eval_recs or [])}
        for r in preg + pdif:
            e = by_run.get((r["run_id"], r["variant"]))
            if e is not None:
                pts.append({"run": r["run_id"], "score": r["score"], "contacts": r["contacts"], "nettes": e["sharp"],
                            "mse_pixel": e["mse_per_pixel"], "suivi_16": e["track_last"]})
        if len(pts) >= 4:
            sc = [x["score"] for x in pts]
            q["correlations_score_qualite_image"] = {
                "n_points": len(pts), "spearman_score_nettes": A._spearman([x["nettes"] for x in pts], sc),
                "spearman_score_mse_pixel": A._spearman([x["mse_pixel"] for x in pts], sc),
                "spearman_score_suivi_16": A._spearman([x["suivi_16"] for x in pts], sc), "points": pts}
        out["q5_planification"] = q
    else:
        out["q5_planification"] = A.manque("régression ou diffusion (n = 3) du cœur non évaluées en planification")
    return out


# ---------------------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------------------
def _label(r: dict) -> str:
    lab = A.FAMILY_LABEL[r["family"]]
    if r["family"] == "diffusion":
        lab += f" {r['variant']}"
    if r["family"] == "tokens":
        lab += f" K={r['K']}"
    return lab


def risk_table(drecs: list[dict], p: float = 0.3) -> list[dict]:
    """Erreur moyenne |Ĉ - C*| sur les états à risque ambigu, par modèle (moyenne sur les graines du cœur)."""
    groups: dict[str, list[dict]] = {}
    for r in drecs:
        if r["group"] == "core" and abs(r["p"] - p) < 1e-9:
            groups.setdefault(_label(r), []).append(r)
    rows = []
    for lab, rr in sorted(groups.items()):
        row = {"modèle": lab, "graines": len(rr), "tirages_m": rr[0]["m"]}
        for k in rr[0]["ks"]:
            row[f"doux_k{k}"] = float(np.mean([x[f"soft_k{k}"] for x in rr]))
            row[f"seuil_k{k}"] = float(np.mean([x[f"hard_k{k}"] for x in rr]))
        rows.append(row)
    return rows


def planning_table(precs: list[dict], instrument: dict | None = None, p: float = 0.3) -> list[dict]:
    rows = []
    ctrl = (instrument or {}).get("controle_planificateur")
    if ctrl:
        for name, key in (("bot aléatoire", "random"), ("bot expert", "expert"), ("planificateur, vrai jeu", "planner")):
            x = ctrl[key]
            rows.append({"joueur": name, "graines": 1, "parties": x["n_games"], "score": x["score"],
                         "contacts_par_partie": x["contacts"], "ramassages_par_partie": x["pickups"]})
    groups: dict[str, list[dict]] = {}
    for r in precs:
        if r["group"] == "core" and abs(r["p"] - p) < 1e-9:
            groups.setdefault("planificateur, " + _label(r), []).append(r)
    for lab, rr in sorted(groups.items()):
        rows.append({"joueur": lab, "graines": len(rr), "parties": rr[0]["n_games"],
                     "score": float(np.mean([x["score"] for x in rr])),
                     "contacts_par_partie": float(np.mean([x["contacts"] for x in rr])),
                     "ramassages_par_partie": float(np.mean([x["pickups"] for x in rr]))})
    return rows


def report_section(drecs: list[dict], precs: list[dict], instrument: dict | None, p: float = 0.3) -> list[str]:
    """Lignes Markdown ajoutées au rapport d'analyse."""
    L = ["## Extension « décision » : tables", "",
         "Définitions et articles qui motivent ces mesures : `rapport/main.pdf`, question 5.", ""]
    exp = (instrument or {}).get("expected")
    if exp:
        L += ["Erreur attendue si les modèles étaient parfaits (prédicteurs factices, vrai jeu) :", "",
              A.markdown_table(exp)]
    rt = risk_table(drecs, p)
    if rt:
        L += ["Estimation du risque : erreur sur le coût de contact, états à risque ambigu :", "", A.markdown_table(rt)]
    pt = planning_table(precs, instrument, p)
    if pt:
        L += ["Planification : scores dans le vrai jeu (mêmes parties pour tous) :", "", A.markdown_table(pt, digits=2)]
    if not (rt or pt or exp):
        L += ["Aucune mesure de l'extension pour l'instant (scripts/validate_decision.py, scripts/evaluate_decision.py).", ""]
    return L
