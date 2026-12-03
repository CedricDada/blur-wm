"""Migration du format de `resultats/` : aucune valeur ne change, seuls des noms de clés et deux textes."""
import json
import math
import os
import shutil
from pathlib import Path

import pytest

from flou.eval import migration as M

ROOT = Path(__file__).resolve().parents[1]
RESULTATS = ROOT / "resultats"
# Copie de resultats/ faite avant la migration, hors du dépôt. Facultative : le test qui s'en sert est sauté sans elle.
AVANT = Path(os.environ.get("FLOU_RESULTATS_AVANT", ROOT.parent / "flou_etat_avant_migration" / "resultats"))


def _eval_ancien():
    return {"run_id": "core-regression-p0.30-s0", "spec": {"family": "regression", "p": 0.3, "note": "H0d"},
            "rho_max": 0.16,
            "variants": [{"variant": "", "summary": {"blur": {"value": 0.98, "ci_lo": 0.97, "ci_hi": float("nan")},
                                                     "p_hat_covers_p": False,
                                                     "rail": {"exploratoire": True, "lecture": "(J9) verdict"}},
                          "chk_h0b": {"ratio_expected": 1.011, "ratio_realized": 0.986, "leak_z": -0.5,
                                      "fit_ok": True, "leak": False, "pass": True},
                          "chk_blur5": {"blur": 0.98, "ci_hi": 0.99, "threshold": 0.05, "pass": False},
                          "seconds": 12.5}]}


def _ecrire(dossier: Path, rel: str, obj) -> Path:
    p = dossier / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    return p


def test_eval_renomme_et_retire_sans_changer_les_valeurs():
    ancien = _eval_ancien()
    nouveau = M.migrer("eval.json", ancien)
    v = nouveau["variants"][0]
    assert list(v) == ["variant", "summary", "controle_plancher", "controle_flou", "seconds"]
    assert v["controle_plancher"] == {"ratio_expected": 1.011, "ratio_realized": 0.986, "leak_z": -0.5}
    assert v["controle_flou"] == {"blur": 0.98, "ci_hi": 0.99}
    assert v["summary"]["rail"]["lecture"] == M.LECTURE_RAIL
    assert nouveau["spec"]["note"] == "controle_p0"
    assert math.isnan(v["summary"]["blur"]["ci_hi"])
    assert ancien["variants"][0]["chk_h0b"]["pass"] is True          # l'original n'est pas modifié
    assert M.egaux(M.migrer("eval.json", nouveau), nouveau)           # une seconde migration ne change rien


def test_instruments():
    inst = {"rho_max": 0.16, "h0a": {"alpha_mae_mix": 0.001, "pass_alpha": True, "pass_pure": True, "pass": True},
            "sensitivity": {"x1": {"rho_max": 0.16, "pure_ok": 0.99, "pass": True}}}
    m = M.migrer("instrument.json", inst)
    assert m == {"rho_max": 0.16, "controle_instrument": {"alpha_mae_mix": 0.001},
                 "sensitivity": {"x1": {"rho_max": 0.16, "pure_ok": 0.99}}}
    dec = {"h0e": {"agreement": 1.0, "threshold": 0.99, "pass": True},
           "h0f": {"planner": {"contacts": 0.3}, "gain_over_random": 4.9, "max_contacts": 0.5, "min_gain": 3.0, "pass": True}}
    for nom in ("decision_instrument.json", "decision_instrument_50parties.json"):
        m = M.migrer(nom, dec)
        assert m == {"controle_lecteur_contact": {"agreement": 1.0},
                     "controle_planificateur": {"planner": {"contacts": 0.3}, "gain_over_random": 4.9}}


def test_spec_sigma_et_fichiers_non_concernes():
    assert M.migrer("spec.json", {"p": 0.3, "note": "H0c"}) == {"p": 0.3, "note": "controle_oracle"}
    assert M.migrer("spec.json", {"note": "n = 1 sans bifurcation"}) == {"note": "n = 1 sans bifurcation"}
    assert M.migrer("sigma_sweep.json", {"lecture": "aucun verdict", "rows": [1]}) == {"lecture": M.LECTURE_SIGMA, "rows": [1]}
    autre = {"h0a": 1, "chk_h0b": 2}
    assert M.migrer("decision.json", autre) == autre


def test_verifier_sur_un_dossier_synthetique(tmp_path):
    avant, apres = tmp_path / "avant", tmp_path / "apres"
    _ecrire(avant, "runs/r/eval.json", _eval_ancien())
    _ecrire(avant, "runs/r/spec.json", {"p": 0.3, "note": "H0c"})
    (avant / "runs/r/log.jsonl").write_text('{"step": 1}\n', encoding="utf-8")
    shutil.copytree(avant, apres)
    assert len(M.migrer_dossier(apres)) == 2
    assert M.migrer_dossier(apres) == []
    bilan = M.verifier(avant, apres)
    assert bilan["fichiers_migres"] == 2 and bilan["fichiers_identiques"] == 1
    assert bilan["valeurs_retirees"] == 5                         # fit_ok, leak, pass ; threshold, pass

    # une valeur modifiée à la main est détectée
    p = apres / "runs/r/eval.json"
    obj = json.loads(p.read_text(encoding="utf-8"))
    obj["variants"][0]["controle_plancher"]["ratio_expected"] = 1.012
    p.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    with pytest.raises(AssertionError):
        M.verifier(avant, apres)


def test_resultats_du_depot_au_format_actuel():
    assert M.fichiers_a_migrer(RESULTATS), "resultats/ introuvable"
    assert M.cles_anciennes_restantes(RESULTATS) == []


@pytest.mark.skipif(not AVANT.is_dir(), reason="pas de copie de resultats/ faite avant la migration")
def test_resultats_du_depot_identiques_a_la_copie_d_avant():
    bilan = M.verifier(AVANT, RESULTATS)
    assert bilan["fichiers_migres"] > 0 and bilan["valeurs_comparees"] > 0


def test_verifier_ne_saute_que_les_sorties_de_l_analyse():
    assert M.regenere(Path("analyse/report.md")) and M.regenere(Path("analyse/fig_flou.png"))
    assert M.regenere(Path("README.md"))
    assert not M.regenere(Path("analyse/instrument.json"))
    assert not M.regenere(Path("analyse/decision_instrument.json"))
    assert not M.regenere(Path("runs/core-regression-p0.30-s0/eval.json"))
    assert not M.regenere(Path("runs/core-regression-p0.30-s0/report.md"))
