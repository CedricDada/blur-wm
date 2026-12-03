#!/usr/bin/env python
"""Analyse exploratoire : OÙ se trouve l'écart des images classées « autre » (ρ > ρmax) ?

La mesure principale reste le classifieur sur l'image entière (`flou.eval.classifier`). Ce script regarde, pour
les images qu'il classe « autre », quelle partie de l'image porte l'écart.

Pour chaque image conservée dans `eval_arrays.npz`, on calcule le reste r = ŷ − (α̂A + (1−α̂)B) et on répartit son
énergie ‖r‖² entre trois zones :

- « ennemi » : pixels où A et B diffèrent (le rail de la bifurcation), dilatés de 2 pixels ;
- « agent »  : pixels où l'agent est dessiné dans A (même position dans A et B), dilatés de 2 pixels ;
- « reste »  : tout le reste de l'image (fond, murs, petit objet).

Puis on recalcule α̂ et ρ en ne gardant que la zone « ennemi » (classifieur restreint au rail). Cela sépare deux
questions : « la bifurcation est-elle tranchée, mélangée ou ratée ? » et « le reste de l'image est-il juste ? ».

Base de mesure. `eval_arrays.npz` ne conserve que 25 images par classe et par run. Les parts d'énergie portent donc
sur 25 images au plus, pas sur les 2 000 états du jeu de test : ce sont des ordres de grandeur, qui disent d'où
vient un écart sans chiffrer précisément une proportion.

Besoin du jeu de test (`data/p0.30/test_bifurcation.npz`, recréé par `make data-test`) pour les images A et B.

Exemples
    uv run scripts/where_other.py                                       # cibles par défaut, affichage seul
    uv run scripts/where_other.py --out resultats/analyse/repartition_autre.json
    uv run scripts/where_other.py core-diffusion-p0.30-s0:n=1
"""
import _bootstrap  # noqa: F401

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CIBLES_DEFAUT = ["core-tokens-K256-p0.30-s0:tau=1", "core-tokens-K256-p0.30-s1:tau=1", "core-tokens-K256-p0.30-s2:tau=1",
                 "core-diffusion-p0.30-s0:n=1", "core-diffusion-p0.30-s0:n=3", "core-regression-p0.30-s0:main"]
NOMS = ["nette-A", "nette-B", "floue", "autre"]
LECTURE = "ordre de grandeur : 25 images par classe au plus, pour chaque run"


def repartition(z, cle: str, a_tout, b_tout, rho_max: float) -> dict | None:
    """Parts de l'énergie du reste par zone et reclassement sur le rail, classe par classe (None sans images)."""
    from flou.eval.classifier import alpha_rho, as_float, classify, dilate, rail_mask
    if f"{cle}__img" not in z.files:
        return None
    idx = z[f"{cle}__img_idx"]
    etat = z[f"{cle}__state"][idx]
    lab = z[f"{cle}__label"][idx]
    yhat = as_float(z[f"{cle}__img"])
    a, b = a_tout[etat], b_tout[etat]
    alpha, rho = alpha_rho(yhat, a, b)
    proj = alpha[:, None, None, None] * a + (1 - alpha[:, None, None, None]) * b
    res2 = ((yhat - proj) ** 2).sum(-1)                       # (N, H, W)
    diff = np.abs(a - b).sum(-1) > 1e-6                       # pixels de la bifurcation
    ennemi = rail_mask(a, b)
    clair = (a.min(-1) > 0.7) & ~diff                         # agent : pixels clairs identiques dans A et B
    agent = dilate(clair) & ~ennemi
    reste = ~(ennemi | agent)
    tot = res2.sum((1, 2)) + 1e-12
    part = {nom: (res2 * m).sum((1, 2)) / tot for nom, m in (("ennemi", ennemi), ("agent", agent), ("reste", reste))}
    masque = ennemi[..., None]
    a_r, r_r = alpha_rho(yhat * masque, a * masque, b * masque)
    lab_r = classify(a_r, r_r, rho_max)
    out = {}
    for c in range(4):
        sel = lab == c
        if not sel.any():
            continue
        deplace = np.bincount(lab_r[sel], minlength=4)
        out[NOMS[c]] = {"n_images": int(sel.sum()),
                        "part_energie": {k: float(v[sel].mean()) for k, v in part.items()},
                        "rho_median": float(np.median(rho[sel])),
                        "classe_sur_le_rail": {NOMS[k]: int(deplace[k]) for k in range(4) if deplace[k]}}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cibles", nargs="*", default=None, help="<run>:<variante>, par exemple core-diffusion-p0.30-s0:n=1")
    ap.add_argument("--runs", type=Path, default=ROOT / "resultats" / "runs")
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--instrument", type=Path, default=ROOT / "resultats" / "analyse" / "instrument.json",
                    help="d'où vient ρmax (jamais une valeur codée en dur : il dépend du jeu de test)")
    ap.add_argument("--p", type=float, default=0.3)
    ap.add_argument("--out", type=Path, default=None, help="fichier JSON où écrire la répartition (facultatif)")
    args = ap.parse_args()

    from flou.data.dataset import BifurcationSet
    from flou.eval.classifier import as_float
    from flou.train import runs as R

    if not args.instrument.exists():
        raise SystemExit(f"{args.instrument} absent : lancer uv run scripts/validate_instrument.py")
    rho_max = json.loads(args.instrument.read_text(encoding="utf-8"))["rho_max"]

    bset = BifurcationSet.load(R.test_file(str(args.data), args.p))
    a_tout, b_tout, _ = bset.counterfactuals()
    a_tout, b_tout = as_float(a_tout), as_float(b_tout)
    print(f"jeu de test p = {args.p} : {len(a_tout)} états, images {a_tout.shape[1:]}, ρmax = {rho_max:.4f}")

    resultats = {}
    for cible in (args.cibles or CIBLES_DEFAUT):
        if ":" not in cible:
            raise SystemExit(f"cible mal formée : {cible!r} (attendu <run>:<variante>)")
        run, cle = cible.split(":", 1)
        chemin = args.runs / run / "eval_arrays.npz"
        if not chemin.exists():
            print(f"{cible} : {chemin} absent")
            continue
        z = np.load(chemin)
        rep = repartition(z, cle, a_tout, b_tout, rho_max)
        if rep is None:
            variantes = sorted({k.split("__")[0] for k in z.files})
            print(f"{cible} : pas d'images conservées pour « {cle} » (variantes présentes : {', '.join(variantes)})")
            continue
        resultats[cible] = rep
        print(f"\n== {cible}   (jusqu'à 25 images par classe)")
        for nom, r in rep.items():
            pe = r["part_energie"]
            print(f"  {nom:8s} n={r['n_images']:2d}  part de ‖reste‖² : ennemi {pe['ennemi']:5.1%}"
                  f"  agent {pe['agent']:5.1%}  reste {pe['reste']:5.1%}   ρ médian {r['rho_median']:.2f}"
                  " | restreint au rail -> " + ", ".join(f"{k} {v}" for k, v in r["classe_sur_le_rail"].items()))

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        doc = {"lecture": LECTURE, "p": args.p, "rho_max": rho_max, "cibles": resultats}
        args.out.write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()
