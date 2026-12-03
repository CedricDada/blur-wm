# resultats/

Copie légère des résultats de la campagne (25 entraînements, p = 0 ; 0,1 ; 0,3 ; 0,5), sans les poids des réseaux.
C'est la source de tous les chiffres et figures du rapport.

- `runs/<run>/` : la configuration (`spec.json`, `train.json`), le coût (`compute.json`), le journal d'entraînement
  (`log.jsonl`), l'évaluation sur les 2 000 états de test (`eval.json`), les coordonnées de chaque prédiction de test
  (`eval_arrays.npz`), et selon le run l'estimation du risque (`decision.json`), le balayage du bruit (`sigma_sweep.json`)
  et, pour les régressions et diffusions du cœur, les 20 parties jouées par le planificateur (`planning.json`).
  Quelques planches d'images servent aux figures du rapport.
- `analyse/` : les sorties de l'analyse.
  - `reponses.json`, `report.md`, `table_*.csv|md`, `calcul.csv`, `fig_*.png` : écrits par `scripts/analyze.py` (valeurs
    par graine, moyennes, intervalles à 95 %, écarts entre familles).
  - `instrument.json` : le seuil ρmax du classifieur et sa vérification sur images synthétiques.
  - `decision_instrument.json` : la validation de l'extension « décision » dans sa configuration finale (20 parties,
    32 suites d'actions par décision).
  - `decision_instrument_50parties.json` : la première validation, avec 50 parties et 64 suites d'actions, faite avant
    que la configuration soit ramenée à 20 parties et 32 suites pour tenir dans le budget.
  - `planification_image_moyenne.json` : le planificateur avec l'image moyenne exacte comme modèle, dans les deux
    configurations (`scripts/plan_image_moyenne.py`, sans GPU).
  - `reference_sigma.json` : le débruiteur exact échantillonné en un pas depuis chaque niveau de bruit σ
    (`scripts/ideal_sigma_reference.py`), référence du balayage de σ.
  - `repartition_autre.json` : la part de l'écart des images « autre » qui vient de l'agent, du rail ou du reste de
    l'image, sur 25 images au plus par classe et par run (`scripts/where_other.py`).
  - `timing.json` : les débits d'entraînement et d'inférence mesurés sur T4.
- `essai_100000_transitions/` : le premier entraînement, écarté pour mémorisation (rapport, annexe A).

Le nom d'un run donne sa famille, sa probabilité p et sa graine, par exemple `core-diffusion-p0.30-s1`.
