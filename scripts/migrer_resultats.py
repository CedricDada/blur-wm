#!/usr/bin/env python
"""Passe les résultats de la campagne au format actuel des clés (détail dans src/flou/eval/migration.py).

Exemples
    uv run python scripts/migrer_resultats.py                    # migre resultats/ en place (sans effet si c'est déjà fait)
    uv run python scripts/migrer_resultats.py --verifier         # resultats/ est-il au format actuel ?
    uv run python scripts/migrer_resultats.py --verifier --avant ../copie_avant/resultats
                                                                 # compare aussi chaque valeur à une copie d'avant
    uv run python scripts/migrer_resultats.py --racine autre/resultats # migre un autre dossier de résultats
"""
import _bootstrap  # noqa: F401

import argparse
import json
from pathlib import Path

from flou.eval import migration as M


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--racine", type=Path, default=_bootstrap.ROOT / "resultats")
    ap.add_argument("--verifier", action="store_true", help="ne modifie rien : contrôle le format, et les valeurs si --avant")
    ap.add_argument("--avant", type=Path, help="copie de la racine faite avant la migration")
    a = ap.parse_args()

    if not a.verifier:
        changes = M.migrer_dossier(a.racine)
        print(f"{len(changes)} fichiers migrés sous {a.racine}")
        for p in changes:
            print(f"  {p.relative_to(a.racine)}")
        return

    restes = M.cles_anciennes_restantes(a.racine)
    if restes:
        raise SystemExit("ancien format encore présent :\n  " + "\n  ".join(restes))
    print(f"{a.racine} : aucun fichier à l'ancien format")
    if a.avant:
        bilan = M.verifier(a.avant, a.racine)
        print(json.dumps(bilan, indent=1, ensure_ascii=False))
        print("valeurs identiques avant et après la migration")


if __name__ == "__main__":
    main()
