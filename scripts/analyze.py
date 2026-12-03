#!/usr/bin/env python
"""Analyse des résultats : réponses descriptives aux cinq questions et aux contrôles, tables, figures, rapport.

Exemples
    uv run scripts/analyze.py                         # runs/ -> reports/
    uv run scripts/analyze.py --runs resultats/runs --instrument resultats/analyse/instrument.json \\
        --decision-instrument resultats/analyse/decision_instrument.json --out reports
    uv run scripts/analyze.py --runs runs_dryrun      # runs SIMULÉS -> reports/dryrun/ (bannière SIMULATION)

Sorties dans --out : reponses.json, report.md, table_erreurs.csv/.md, calibration_par_n.csv, calcul.csv, fig_*.png ;
si l'extension « décision » a été mesurée (scripts/evaluate_decision.py) : table_risque.csv, table_planification.csv.
Les blocs de la question 5 restent vides tant que ces mesures manquent : le reste de l'analyse n'en dépend pas.
Des runs simulés ne sont jamais écrits dans reports/ (il est réservé aux vrais résultats).
"""
import _bootstrap  # noqa: F401

import argparse
import json
from pathlib import Path

from flou.eval import analysis as A
from flou.eval import decision_analysis as DA
from flou.eval import report as RP
from flou.train import runs as R


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--instrument", type=Path, default=Path("reports/instrument.json"))
    ap.add_argument("--decision-instrument", type=Path, default=Path("reports/decision_instrument.json"))
    ap.add_argument("--out", type=Path, default=None, help="défaut : reports (ou reports/dryrun si runs simulés)")
    ap.add_argument("--p-core", type=float, default=0.3)
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()

    if not args.runs.is_dir():
        raise SystemExit(f"{args.runs} introuvable : lancer scripts/train.py / scripts/run_plan.py "
                         "(ou scripts/dry_run.py pour une répétition simulée)")
    recs = A.load_records(args.runs)
    if not recs:
        raise SystemExit(f"aucun eval.json dans {args.runs}/*/ : lancer scripts/evaluate.py")
    simulated = RP.is_simulated(args.runs)
    out = args.out or Path("reports/dryrun" if simulated else "reports")
    if simulated and out.resolve() == Path("reports").resolve():
        raise SystemExit("runs SIMULÉS : refus d'écrire dans reports/ (réservé aux vrais résultats) ; utiliser reports/dryrun")
    out.mkdir(parents=True, exist_ok=True)

    inst = json.loads(args.instrument.read_text(encoding="utf-8")) if args.instrument.exists() else None
    if simulated and inst is None:
        alt = out / "instrument.json"
        inst = json.loads(alt.read_text(encoding="utf-8")) if alt.exists() else None
    rep = A.reponses(recs, inst, p_core=args.p_core)

    # extension « décision » : facultative, ses blocs disent ce qui manque si rien n'a été mesuré
    dinst_path = out / "decision_instrument.json" if simulated else args.decision_instrument
    dinst = json.loads(dinst_path.read_text(encoding="utf-8")) if dinst_path.exists() else None
    drecs, precs = DA.load_decision(args.runs), DA.load_planning(args.runs)
    rep.update(DA.reponses(drecs, precs, dinst, recs, args.p_core))
    if drecs:
        A.write_csv(DA.risk_table(drecs, args.p_core), out / "table_risque.csv")
    if precs:
        A.write_csv(DA.planning_table(precs, dinst, args.p_core), out / "table_planification.csv")
    rep["_statistiques"] = A.statistiques(3)
    rep["_sources"] = {"runs": args.runs.as_posix(), "instrument": args.instrument.as_posix() if inst else None,
                       "decision_instrument": Path(dinst_path).as_posix() if dinst else None}
    rep["_simulation"] = simulated
    (out / "reponses.json").write_text(json.dumps(rep, indent=1, default=float, ensure_ascii=False), encoding="utf-8")

    table = A.model_error_table(recs, args.p_core)
    A.write_csv(table, out / "table_erreurs.csv")
    (out / "table_erreurs.md").write_text(A.markdown_table(table), encoding="utf-8")
    cal = A.calibration_by_n(recs, args.p_core)
    if cal:
        A.write_csv(cal, out / "calibration_par_n.csv")
    A.write_csv(A.compute_report(recs), out / "calcul.csv")

    figs = []
    if not args.no_figures:
        try:
            from flou.eval import analysis_figs as F
            figs = F.all_figures(recs, out, args.p_core)
        except ImportError as e:
            print(f"figures ignorées ({e})")
    (out / "report.md").write_text(
        RP.render_report(recs, rep, R.build_plan(), args.runs, simulated, args.p_core, figs,
                         decision={"risk": drecs, "planning": precs, "instrument": dinst}), encoding="utf-8")

    if simulated:
        print("*** SIMULATION : aucun résultat scientifique ***")
    for k, v in rep.items():
        if not k.startswith("_"):
            print(f"{k:<30} {'non décrit : ' + v['manque'] if 'manque' in v else 'décrit'}")
    print(f"\n{len(recs)} enregistrements -> {out}/ (report.md, reponses.json, tables, {len(figs)} figures)")


if __name__ == "__main__":
    main()
