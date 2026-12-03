#!/usr/bin/env python
"""Planificateur avec l'image moyenne EXACTE comme modèle : ce que ferait une régression parfaite. Sans GPU.

Le vrai jeu sert de modèle, mais au lieu de tirer la branche de l'ennemi il rend l'image moyenne p·A + (1 − p)·B,
parfaitement propagée d'un pas à l'autre (`flou.eval.planning.SimulatorModel`, mode « mean »). Le lecteur de contact
doux lit alors directement le risque attendu. On le compare au planificateur qui dispose du vrai jeu échantillonné
(contrôle du planificateur, dans `decision_instrument*.json`), sur les mêmes parties.

Deux configurations, celles des deux validations de l'extension « décision » :

    premiere   50 parties, 64 suites d'actions par décision (première validation, decision_instrument_50parties.json)
    finale     20 parties, 32 suites d'actions par décision (configuration de la campagne, decision_instrument.json)

Un seul tirage par suite candidate : l'image moyenne est déterministe. Comptez une dizaine de minutes sur deux cœurs.

Exemple
    uv run scripts/plan_image_moyenne.py --out resultats/analyse/planification_image_moyenne.json
"""
import _bootstrap  # noqa: F401

import argparse
import json
from dataclasses import replace
from pathlib import Path

from flou.eval import planning as P
from flou.game import GameConfig

CONFIGURATIONS = {"premiere": (50, 64), "finale": (20, 32)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--p", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0, help="graine des parties (0 : les parties des deux validations)")
    ap.add_argument("--out", type=Path, default=None, help="fichier JSON où écrire le résultat (facultatif)")
    args = ap.parse_args()

    cfg = GameConfig().with_p(args.p)
    sortie = {"p": args.p, "seed": args.seed, "modele": "image moyenne exacte, lecteur doux", "configurations": {}}
    for nom, (parties, candidats) in CONFIGURATIONS.items():
        pc = replace(P.PlanConfig(), candidates=candidats, samples=1)
        res = P.play(P.SimulatorModel(cfg, "mean"), cfg, pc, n_games=parties, seed=args.seed)
        res.pop("per_game")
        sortie["configurations"][nom] = res
        print(f"{nom:9s} {parties} parties, {candidats} candidats : {P.play_line(res)} ({res['seconds']:.0f} s)")
    if args.out:
        args.out.write_text(json.dumps(sortie, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"-> {args.out}")


if __name__ == "__main__":
    main()
