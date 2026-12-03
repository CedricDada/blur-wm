"""Répétition générale : analyse de bout en bout sur des runs SIMULÉS par des prédicteurs factices.

Rien ici ne mesure un effet : on vérifie que l'analyse retrouve chaque effet qu'on y a mis, et que ses intervalles
restent larges quand les données ne permettent pas mieux.
"""
import json

import numpy as np
import pytest

from flou.eval import analysis as A
from flou.eval import dryrun, instrument
from flou.train import runs as R


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("dry")
    plan = R.build_plan(steps=100)
    dryrun.simulate_plan(plan, root / "data", root / "runs", rho_max=0.16, n_states=300, seed=3)
    files = sorted((root / "data").glob("p*/test_bifurcation.npz"))
    inst = instrument.validate_instrument(files, noise_sigma=0.01)
    recs = A.load_records(root / "runs")
    return {"root": root, "plan": plan, "recs": recs, "inst": inst}


def test_plan_has_25_runs():
    plan = R.build_plan()
    assert R.summarize_plan(plan) == {"core": 9, "control": 3, "k_axis": 6, "grid": 1, "p_axis": 6, "total": 25}
    assert len({r.run_id for r in plan}) == 25
    order = [r.group for r in plan]
    # ordre de priorité : cœur et contrôles avant l'axe K, avant la grille, avant l'axe p (sacrifié en premier)
    assert order.index("k_axis") > max(i for i, g in enumerate(order) if g in ("core", "control"))
    assert order.index("grid") > max(i for i, g in enumerate(order) if g == "k_axis")
    assert order.index("p_axis") > order.index("grid")
    assert {r.seed for r in plan if r.group == "core"} == {0, 1, 2}
    assert sorted({r.K for r in plan if r.family == "tokens"}) == [64, 256, 1024]
    assert [r for r in plan if r.group == "grid"][0].grid == 16


def test_runspec_validation_and_roundtrip(tmp_path):
    with pytest.raises(ValueError):
        R.RunSpec("tokens", "core", 0.3, 0)                    # K manquant
    with pytest.raises(ValueError):
        R.RunSpec("regression", "core", 0.3, 0, K=64)          # K interdit hors jetons
    with pytest.raises(ValueError):
        R.RunSpec("regression", "bogus", 0.3, 0)
    s = R.RunSpec("tokens", "k_axis", 0.3, 2, K=64, steps=1000)
    s.save(tmp_path)
    assert R.RunSpec.load(tmp_path) == s
    assert s.stage_steps() == {"vq": 400, "gpt": 600} and s.images_seen == 1000 * 64
    assert R.RunSpec("regression", "core", 0.3, 0).stage_steps() == {"main": 20000}


def test_matched_budget_across_families():
    plan = R.build_plan(steps=5000, batch_size=64)
    core = [r for r in plan if r.group == "core"]
    assert len({r.images_seen for r in core}) == 1                 # mêmes images vues
    assert len({r.batch_size for r in core}) == 1
    assert all(sum(r.stage_steps().values()) == r.steps for r in plan)   # C : VQ-VAE + Transformer = même total


def test_estimated_hours_scale_with_steps():
    plan = R.build_plan(steps=1000)
    sps = {"regression": 0.3, "oracle": 0.3, "diffusion": 0.4, "tokens-vq": 0.2, "tokens-gpt": 0.3}
    h1 = R.estimate_hours(plan, sps)
    h2 = R.estimate_hours(R.with_steps(plan, 2000), sps)
    assert h2 == pytest.approx(2 * h1, rel=0.01)


def test_records_cover_all_runs(world):
    ids = {r["run_id"] for r in world["recs"]}
    assert ids == {r.run_id for r in world["plan"]}
    dif = A.select(world["recs"], family="diffusion", group="core", seed=0)
    assert sorted(r["n_steps"] for r in dif) == [1, 3, 5, 20]


def _cles(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            yield from _cles(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _cles(v)


def test_reponses_describe_the_planted_effects(world):
    v = A.reponses(world["recs"], world["inst"])
    assert v["controle_instrument"]["pures_bien_classees"] > 0.9
    assert v["controle_regression_plancher"]["rapport_en_esperance"]["moyenne"] == pytest.approx(1.0, abs=0.01)
    assert v["controle_oracle"]["flou"] == 0.0 and v["controle_p0"]["regression"]["flou"] == 0.0
    q1 = v["q1_flou"]
    assert q1["regression"]["flou"]["moyenne"] == pytest.approx(1.0) and len(q1["regression"]["flou"]["par_graine"]) == 3
    assert q1["diffusion_n3"]["flou"]["moyenne"] == 0.0
    assert q1["ecart_flou_regression_moins_diffusion_n3"]["methode"] == "Welch"
    # n = 1 simulé comme une régression idéale : tout flou, et l'écart avec n = 3 est apparié (mêmes réseaux)
    e2 = v["q2_pas"]["ecart_flou_n1_moins_n3"]["image_entiere"]
    assert e2["methode"] == "apparié" and e2["ecart"] == pytest.approx(1.0)
    cov = v["q2_pas"]["couverture_sigma_entrainement"]["au_dessus"]
    assert cov["5"] > cov["20"] > cov["80"] > 0
    # le biais d'Euler du cas jouet est mis dans les prédicteurs factices : p̂(n=3) ≈ 0,19 au lieu de 0,3,
    # et la référence calculée par l'analyse le retrouve
    q3 = v["q3_calibration"]
    ph3 = q3["par_n"]["n=3"]["p_hat"]["moyenne"]
    assert 0.1 < ph3 < 0.25
    assert q3["reference_debruiteur_exact_1d"]["p_hat_par_n"]["n=3"] == pytest.approx(ph3, abs=0.04)
    assert all(len(x["ic95"]) == 2 for x in q3["par_n"]["n=3"]["p_hat_par_graine"])
    q4 = v["q4_dictionnaire"]
    gap = q4["ecart_K64_moins_K1024"]["rappel"]
    assert gap["ecart"] < -0.2 and gap["ic95"][1] < 0
    assert set(q4["par_K"]) == {"K=64", "K=256", "K=1024"}
    assert v["q4_annexe_suivi_16"]["n_points"] == 9
    # aucun statut ni règle de décision dans les réponses
    assert not {"status", "regle", "ver" + "dict"} & set(_cles(v))


def test_reponses_say_what_is_missing(world):
    only_reg = [r for r in world["recs"] if r["family"] == "regression" and r["group"] == "core"]
    v = A.reponses(only_reg, None, with_reference=False)
    assert "manque" in v["controle_instrument"] and "manque" in v["q1_flou"]
    assert "manque" in v["q2_pas"] and "manque" in v["q4_dictionnaire"]
    assert "manque" not in v["controle_regression_plancher"]        # ce qui peut être décrit l'est


def test_a_gap_inside_the_noise_gives_an_interval_that_contains_zero(world):
    recs = json.loads(json.dumps(world["recs"], default=float))
    for r in recs:
        if r["family"] == "tokens" and r["K"] == 64:
            r["recall"] = 0.69
        if r["family"] == "tokens" and r["K"] == 1024:
            r["recall"] = 0.7 + (0.3 if r["seed"] == 0 else -0.3 if r["seed"] == 1 else 0.0)
    gap = A.reponses(recs, world["inst"], with_reference=False)["q4_dictionnaire"]["ecart_K64_moins_K1024"]["rappel"]
    assert gap["ic95"][0] < 0 < gap["ic95"][1]


def test_statistiques_summarise_what_three_seeds_can_show():
    s = A.statistiques(3)
    assert s["t_student"] == pytest.approx(4.303, abs=1e-3)
    assert s["puissance_t_non_apparie"]["ecart_2_ecarts_types"] == pytest.approx(0.46, abs=0.01)


def test_tables_and_csv(world, tmp_path):
    tab = A.model_error_table(world["recs"])
    names = {r["modèle"] for r in tab}
    assert any(n.startswith("A.") for n in names) and any("n=3" in n for n in names) and any("K=64" in n for n in names)
    reg = next(r for r in tab if r["modèle"].startswith("A."))
    assert reg["flou"] == pytest.approx(1.0) and reg["mse_sur_plancher"] == pytest.approx(1.0, abs=0.01)
    d3 = next(r for r in tab if "n=3" in r["modèle"])
    assert d3["flou"] == 0.0 and d3["effondrement_de_mode"] == 0.0           # net, biaisé (p̂ ≈ 0,19) mais pas effondré
    collapsed = json.loads(json.dumps(world["recs"], default=float))
    for r in collapsed:
        if r["family"] == "diffusion" and r["n_steps"] == 3 and r["group"] == "core":
            r["p_hat"] = 0.0                                                    # une seule branche produite
    assert next(r for r in A.model_error_table(collapsed) if "n=3" in r["modèle"])["effondrement_de_mode"] == 1.0
    k64 = next(r for r in tab if "K=64" in r["modèle"])
    k1024 = next(r for r in tab if "K=1024" in r["modèle"])
    assert k64["perte_petit_objet"] > k1024["perte_petit_objet"] + 0.2
    path = A.write_csv(tab, tmp_path / "t.csv")
    assert path.read_text(encoding="utf-8").splitlines()[0].startswith("modèle,graines")
    assert "| modèle |" in A.markdown_table(tab)
    cal = A.calibration_by_n(world["recs"])
    assert [c["n"] for c in cal] == [1, 3, 5, 20] and 0.1 < cal[1]["p_hat_moyen"] < 0.25
    comp = A.compute_report(world["recs"])
    assert len(comp) == 25 and comp[0]["heures_gpu"] == 1.5


def test_figures_are_written(world, tmp_path):
    pytest.importorskip("matplotlib")
    from flou.eval import analysis_figs as F
    made = F.all_figures(world["recs"], tmp_path)
    assert {m.name for m in made} == {"fig_flou.png", "fig_flou_selon_p.png", "fig_calibration.png",
                                      "fig_rappel.png", "fig_rollout.png", "fig_mse_plancher.png"}
    assert all(m.stat().st_size > 5_000 for m in made)


def test_dryrun_outputs_are_labelled_as_simulation(world):
    d = next((world["root"] / "runs").iterdir())
    ev = json.loads((d / "eval.json").read_text(encoding="utf-8"))
    assert ev["SIMULATION"] is True and ev["probe"] == "SIMULATION"
    assert json.loads((d / "compute.json").read_text(encoding="utf-8"))["gpu"] == "SIMULATION"
