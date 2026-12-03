"""Rapport Markdown des résultats : réponses descriptives, tables, runs manquants, limites. NumPy seulement.

Un rapport issu de runs SIMULÉS (`flou.eval.dryrun`) porte une bannière explicite et ne doit jamais être lu
comme un résultat : il sert à vérifier que l'analyse tourne et retrouve les effets qu'on y a plantés.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from . import analysis as A
from . import decision_analysis as DA

TITRES = {
    "controle_instrument": "Contrôle de l'instrument, sans entraînement (mélanges synthétiques)",
    "controle_regression_plancher": "Contrôle : régression au plancher de Bayes",
    "controle_oracle": "Contrôle : régresseur oracle, qui reçoit la branche tirée",
    "controle_p0": "Contrôle : jeu sans hasard (p = 0)",
    "q1_flou": "Q1. La régression dessine-t-elle le mélange, les générateurs tranchent-ils ?",
    "q2_pas": "Q2. Un seul pas de diffusion produit-il la moyenne ?",
    "q3_calibration": "Q3. Les images nettes respectent-elles la probabilité des branches ?",
    "q4_dictionnaire": "Q4. La taille du dictionnaire des jetons affecte-t-elle les petits détails ?",
    "q4_annexe_suivi_16": "Q4, annexe. Les mesures à un pas prédisent-elles le suivi à 16 pas ? (jetons)",
    **DA.TITRES,
}

LIMITS = (
    "3 graines par condition du cœur, une seule pour l'axe p et la grille 16 x 16. À 2 degrés de liberté, le quantile de "
    "Student vaut 4,30 : les intervalles sont larges, et un intervalle qui contient 0 n'est pas une absence d'écart.",
    "ρmax est réglé sur un bruit synthétique : la part « autre » dépend de ce choix (sensibilité x 0,5 / x 1 / x 2 dans "
    "instrument.json).",
    "Le classifieur n'a pas été comparé à un jugement humain.",
)


def missing_runs(plan, runs_dir: str | Path) -> list[str]:
    """Identifiants du plan sans eval.json."""
    root = Path(runs_dir)
    return [r.run_id for r in plan if not (root / r.run_id / "eval.json").exists()]


def is_simulated(runs_dir: str | Path) -> bool:
    """Vrai si au moins un eval.json, decision.json ou planning.json porte la marque SIMULATION (flou.eval.dryrun)."""
    for name in ("eval.json", "decision.json", "planning.json"):
        for f in Path(runs_dir).glob(f"*/{name}"):
            try:
                if json.loads(f.read_text(encoding="utf-8")).get("SIMULATION"):
                    return True
            except json.JSONDecodeError:
                continue
    return False


def _cell(text) -> str:
    """Un « | » dans une cellule Markdown casserait le tableau."""
    return str(text).replace("|", "\\|")


def _f(v, digits: int = 3) -> str:
    if v is None:
        return "–"
    if isinstance(v, float):
        return "nan" if math.isnan(v) else f"{v:.{digits}f}"
    return str(v)


def _ic(ic) -> str:
    return "–" if not ic else f"[{_f(ic[0])} ; {_f(ic[1])}]"


def _lignes(bloc, chemin: str = "") -> list[list[str]]:
    """Aplatit un bloc de réponses en lignes « mesure | par graine | moyenne | IC à 95 % »."""
    rows = []
    if isinstance(bloc, dict):
        if "par_graine" in bloc:                                  # stats.describe
            return [[chemin, " ; ".join(_f(v) for v in bloc["par_graine"]), _f(bloc["moyenne"]), _ic(bloc["ic95"])]]
        if "methode" in bloc and "ecart" in bloc:                 # stats.diff_ci
            return [[chemin, f"écart ({bloc['methode']}, {bloc['ddl']:.1f} ddl)", _f(bloc["ecart"]), _ic(bloc["ic95"])]]
        for k, v in bloc.items():
            if k in ("points", "references_sans_modele_appris", "reglages"):
                continue
            rows += _lignes(v, f"{chemin} / {k}" if chemin else k)
    elif isinstance(bloc, list):
        if all(isinstance(x, (int, float)) for x in bloc):
            return [[chemin, " ; ".join(_f(x) for x in bloc), "", ""]]
        for i, x in enumerate(bloc):
            rows += _lignes(x, f"{chemin} [{i}]")
    elif bloc is not None:
        return [[chemin, "", _f(bloc), ""]]
    return rows


def render_block(nom: str, bloc: dict) -> list[str]:
    L = [f"### {TITRES.get(nom, nom)}", "", f"`{nom}`", ""]
    if "manque" in bloc:
        return L + [f"Non décrit : {bloc['manque']}.", ""]
    rows = _lignes(bloc)
    L += ["| mesure | par graine | valeur ou moyenne | IC à 95 % |", "|---|---|---|---|"]
    L += ["| " + " | ".join(_cell(c) for c in r) + " |" for r in rows]
    return L + [""]


def render_report(recs: list[dict], reponses: dict, plan=None, runs_dir: str | Path | None = None,
                  simulated: bool = False, p: float = 0.3, figures: list[Path] | None = None,
                  decision: dict | None = None) -> str:
    """`decision` (facultatif) : {"risk": enregistrements de decision.json, "planning": ceux de planning.json,
    "instrument": contenu de decision_instrument.json} -> tables de l'extension « décision »."""
    L: list[str] = []
    if simulated:
        L += ["> **SIMULATION, AUCUN RÉSULTAT SCIENTIFIQUE.** Ces chiffres viennent de prédicteurs factices (flou.eval.dryrun) "
              "dans lesquels des effets ont été plantés à la main ; ils vérifient la chaîne d'analyse, pas les modèles.", ""]
    L += ["# Rapport d'analyse", ""]
    n_runs = len({r["run_id"] for r in recs})
    L.append(f"{n_runs} runs évalués, {len(recs)} variantes d'échantillonnage. Étude exploratoire : pour chaque mesure, "
             "les valeurs par graine, leur moyenne et l'intervalle de Student à 95 % de la moyenne ; pour une comparaison, "
             "l'écart et son intervalle (Welch entre familles, apparié entre deux échantillonnages des mêmes réseaux).")
    if plan is not None and runs_dir is not None:
        miss = missing_runs(plan, runs_dir)
        if miss:
            L.append(f"\n**Runs du plan sans résultat ({len(miss)}/{len(plan)}) :** " + ", ".join(miss) + ".")
    L += ["", "## Réponses", ""]
    for nom, bloc in reponses.items():
        if nom.startswith("_") or not isinstance(bloc, dict):
            continue
        L += render_block(nom, bloc)
    L += ["## Types d'erreur par modèle", "", A.markdown_table(A.model_error_table(recs, p))]
    cal = A.calibration_by_n(recs, p)
    if cal:
        L += ["## Calibration de la diffusion selon le nombre de pas n", "", A.markdown_table(cal)]
    comp = A.compute_report(recs)
    if comp:
        total = sum(r["heures_gpu"] for r in comp if r["heures_gpu"] == r["heures_gpu"])
        L += ["## Calcul consommé", "", f"Total : {total:.1f} h de GPU sur {len(comp)} runs.", "", A.markdown_table(comp)]
    if decision is not None:
        L += DA.report_section(decision.get("risk", []), decision.get("planning", []), decision.get("instrument"), p)
    if figures:
        L += ["## Figures", ""] + [f"- {f.name}" for f in figures] + [""]
    L += ["## Limites", ""] + [f"- {x}" for x in LIMITS + (DA.LIMITS if decision is not None else ())] + [""]
    return "\n".join(L)
