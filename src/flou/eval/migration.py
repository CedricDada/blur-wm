"""Passage des résultats de la campagne (`resultats/`) au format actuel des clés. NumPy n'est pas nécessaire.

Les premiers runs ont été écrits avec des noms de contrôles codés (`chk_h0b`, `h0a`...) et des booléens tirés de
seuils (`pass`, `fit_ok`, `leak`). Ce module renomme ces clés, retire les booléens et les seuils de décision, et
réécrit deux textes descriptifs. Il ne touche à aucune autre valeur.

Fichier par fichier :

    eval.json             variants[].chk_h0b   -> controle_plancher  (retirés : fit_ok, leak, pass)
                          variants[].chk_blur5 -> controle_flou      (retirés : threshold, pass)
                          variants[].summary.rail.lecture            (texte réécrit)
                          spec.note                                  (« H0c » -> « controle_oracle », « H0d » -> « controle_p0 »)
    spec.json             note                                       (même correspondance)
    sigma_sweep.json      lecture                                    (texte réécrit)
    instrument.json       h0a -> controle_instrument                 (retirés : pass, pass_alpha, pass_pure)
                          sensitivity.*.pass                         (retiré)
    decision_instrument*.json
                          h0e -> controle_lecteur_contact            (retirés : threshold, pass)
                          h0f -> controle_planificateur              (retirés : max_contacts, min_gain, pass)

`verifier` compare un dossier avant migration et un dossier après : chaque fichier migré doit être exactement la
migration de son original, chaque valeur numérique ou booléenne doit se retrouver à l'identique au bout de son
nouveau chemin (sauf les clés retirées, listées ci-dessus), et les autres fichiers (`.npz`, `.jsonl`, images...)
doivent être identiques octet pour octet. Font exception les textes (`README.md`) et les sorties de
`scripts/analyze.py` dans `analyse/` (rapport, tableaux, réponses) : elles ne contiennent aucune mesure propre, se
recalculent à partir des runs vérifiés, et `verdicts.json` a été retiré de l'analyse.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

NOTES = {"H0c": "controle_oracle", "H0d": "controle_p0"}
LECTURE_RAIL = "classifieur restreint au rail de la bifurcation ; mesure exploratoire"
LECTURE_SIGMA = "un pas d'Euler depuis chaque sigma ; diagnostic exploratoire"

# (ancien nom, nouveau nom, clés retirées), par type de fichier et par niveau
VARIANTE = {"chk_h0b": ("controle_plancher", {"fit_ok", "leak", "pass"}),
            "chk_blur5": ("controle_flou", {"threshold", "pass"})}
INSTRUMENT = {"h0a": ("controle_instrument", {"pass", "pass_alpha", "pass_pure"})}
DECISION = {"h0e": ("controle_lecteur_contact", {"threshold", "pass"}),
            "h0f": ("controle_planificateur", {"max_contacts", "min_gain", "pass"})}

# Ces anciens noms ne doivent plus apparaître nulle part après la migration.
ANCIENNES_CLES = set(VARIANTE) | set(INSTRUMENT) | set(DECISION)


# Sorties de scripts/analyze.py (recalculées à partir des runs) et textes : pas de mesure à comparer
SORTIES_ANALYSE = {"report.md", "reponses.json", "verdicts.json", "calcul.csv", "calibration_par_n.csv",
                   "table_erreurs.csv", "table_erreurs.md", "table_planification.csv", "table_risque.csv"}


def regenere(rel: Path) -> bool:
    """Vrai pour un fichier que `verifier` ne compare pas : un README, ou une sortie de l'analyse dans `analyse/`."""
    return rel.name == "README.md" or (rel.parts[:1] == ("analyse",) and
                                       (rel.name in SORTIES_ANALYSE or rel.name.startswith("fig_")))


def type_de_fichier(nom: str) -> str | None:
    if nom in ("eval.json", "spec.json", "sigma_sweep.json", "instrument.json"):
        return nom[:-5]
    if nom.startswith("decision_instrument") and nom.endswith(".json"):
        return "decision_instrument"
    return None


def _renomme(d: dict, table: dict) -> dict:
    """Renomme les clés de `table` en gardant leur place dans le dictionnaire, et retire les clés listées."""
    out = {}
    for k, v in d.items():
        if k in table:
            nouveau, retires = table[k]
            out[nouveau] = {kk: vv for kk, vv in v.items() if kk not in retires} if isinstance(v, dict) else v
        else:
            out[k] = v
    return out


def _note(spec: dict) -> dict:
    if isinstance(spec.get("note"), str) and spec["note"] in NOTES:
        spec = {**spec, "note": NOTES[spec["note"]]}
    return spec


def migrer(nom: str, obj):
    """Renvoie la version migrée de `obj`, contenu du fichier `nom`. Une copie : l'original n'est pas modifié.
    Appliquée à un fichier déjà migré, elle ne change rien."""
    genre = type_de_fichier(nom)
    obj = copy.deepcopy(obj)
    if genre == "eval":
        if isinstance(obj.get("spec"), dict):
            obj["spec"] = _note(obj["spec"])
        variantes = []
        for v in obj.get("variants", []):
            v = _renomme(v, VARIANTE)
            rail = v.get("summary", {}).get("rail")
            if isinstance(rail, dict) and "lecture" in rail:
                rail["lecture"] = LECTURE_RAIL
            variantes.append(v)
        if "variants" in obj:
            obj["variants"] = variantes
    elif genre == "spec":
        obj = _note(obj)
    elif genre == "sigma_sweep":
        if "lecture" in obj:
            obj["lecture"] = LECTURE_SIGMA
    elif genre == "instrument":
        obj = _renomme(obj, INSTRUMENT)
        for v in obj.get("sensitivity", {}).values():
            v.pop("pass", None)
    elif genre == "decision_instrument":
        obj = _renomme(obj, DECISION)
    return obj


# ---------------------------------------------------------------------------------------
# Lecture et écriture en gardant la mise en forme d'origine
# ---------------------------------------------------------------------------------------
def lire(chemin: Path):
    texte = chemin.read_text(encoding="utf-8")
    return json.loads(texte), texte


def _forme(texte: str) -> dict:
    lignes = texte.splitlines()
    retrait = len(lignes[1]) - len(lignes[1].lstrip(" ")) if len(lignes) > 1 else 1
    return {"indent": retrait or None, "ensure_ascii": "\\u" in texte or texte.isascii(),
            "fin": "\n" if texte.endswith("\n") else ""}


def ecrire(chemin: Path, obj, texte_original: str) -> None:
    f = _forme(texte_original)
    chemin.write_text(json.dumps(obj, indent=f["indent"], ensure_ascii=f["ensure_ascii"]) + f["fin"], encoding="utf-8")


def fichiers_a_migrer(racine: Path) -> list[Path]:
    return sorted(p for p in racine.rglob("*.json") if type_de_fichier(p.name))


def migrer_dossier(racine: str | Path) -> list[Path]:
    """Migre en place tous les fichiers concernés sous `racine`. Renvoie ceux qui ont changé."""
    changes = []
    for p in fichiers_a_migrer(Path(racine)):
        obj, texte = lire(p)
        nouveau = migrer(p.name, obj)
        if not egaux(nouveau, obj):
            ecrire(p, nouveau, texte)
            changes.append(p)
    return changes


# ---------------------------------------------------------------------------------------
# Vérification
# ---------------------------------------------------------------------------------------
def egaux(a, b) -> bool:
    """Égalité profonde où NaN est égal à NaN, et où l'ordre des clés compte."""
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return list(a) == list(b) and all(egaux(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(egaux(x, y) for x, y in zip(a, b))
    return a == b


def feuilles(obj, chemin: tuple = ()) -> dict[tuple, object]:
    """Toutes les valeurs qui ne sont pas du texte (nombres, booléens, null), indexées par leur chemin."""
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(feuilles(v, chemin + (k,)))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.update(feuilles(v, chemin + (i,)))
    elif not isinstance(obj, str):
        out[chemin] = obj
    return out


def nouveau_chemin(nom: str, chemin: tuple) -> tuple | None:
    """Chemin d'une valeur après migration ; None si la clé est retirée. Écrit indépendamment de `migrer`,
    pour que la vérification ne se contente pas de rejouer la migration."""
    genre = type_de_fichier(nom)
    tables = []
    if genre == "eval" and len(chemin) >= 3 and chemin[0] == "variants":
        tables = [(2, VARIANTE)]
    elif genre == "instrument":
        tables = [(0, INSTRUMENT)]
        if len(chemin) == 3 and chemin[0] == "sensitivity" and chemin[2] == "pass":
            return None
    elif genre == "decision_instrument":
        tables = [(0, DECISION)]
    for niveau, table in tables:
        cle = chemin[niveau]
        if cle in table:
            nouveau, retires = table[cle]
            if len(chemin) > niveau + 1 and chemin[niveau + 1] in retires:
                return None
            chemin = chemin[:niveau] + (nouveau,) + chemin[niveau + 1:]
    return chemin


def verifier(avant: str | Path, apres: str | Path) -> dict:
    """Compare deux copies de `resultats/`. Lève AssertionError à la première différence ; renvoie un bilan."""
    avant, apres = Path(avant), Path(apres)
    bilan = {"fichiers_migres": 0, "valeurs_comparees": 0, "valeurs_retirees": 0, "fichiers_identiques": 0,
             "sorties_regenerees": 0}
    for pa in sorted(p for p in avant.rglob("*") if p.is_file()):
        rel = pa.relative_to(avant)
        pb = apres / rel
        if regenere(rel):
            bilan["sorties_regenerees"] += 1
            continue
        assert pb.exists(), f"{rel} : absent après la migration"
        if not type_de_fichier(pa.name):
            assert pa.read_bytes() == pb.read_bytes(), f"{rel} : modifié alors qu'il n'est pas concerné"
            bilan["fichiers_identiques"] += 1
            continue
        a, _ = lire(pa)
        b, _ = lire(pb)
        assert egaux(migrer(pa.name, a), b), f"{rel} : ne correspond pas à la migration de l'original"
        fa, fb = feuilles(a), feuilles(b)
        attendu = {}
        for chemin, v in fa.items():
            nc = nouveau_chemin(pa.name, chemin)
            if nc is None:
                bilan["valeurs_retirees"] += 1
            else:
                attendu[nc] = v
        assert set(attendu) == set(fb), f"{rel} : valeurs ajoutées ou perdues {set(attendu) ^ set(fb)}"
        for c, v in attendu.items():
            assert egaux(v, fb[c]), f"{rel} : {c} vaut {fb[c]!r} au lieu de {v!r}"
        bilan["valeurs_comparees"] += len(attendu)
        bilan["fichiers_migres"] += 1
    nouveaux = {p.relative_to(apres) for p in apres.rglob("*") if p.is_file()} - \
               {p.relative_to(avant) for p in avant.rglob("*") if p.is_file()}
    bilan["fichiers_nouveaux"] = sorted(str(p) for p in nouveaux)
    return bilan


def cles_anciennes_restantes(racine: str | Path) -> list[str]:
    """Liste les fichiers où subsiste une clé ou une note de l'ancien format (vide si la migration est faite)."""
    restes = []
    for p in fichiers_a_migrer(Path(racine)):
        obj, _ = lire(p)
        if not egaux(migrer(p.name, obj), obj):
            restes.append(str(p))
    return restes
