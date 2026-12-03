# Où naît le flou ?

Un modèle du monde prédit l'image suivante d'un jeu à partir des images passées et de l'action jouée. Quand le futur est
incertain, un modèle entraîné à l'erreur quadratique dessine la moyenne des futurs possibles, donc une image floue, alors
qu'un modèle génératif est censé en tirer un seul. Sur un vrai jeu, on le constate sans pouvoir le mesurer, faute de
connaître la loi des futurs. Ce projet construit un jeu où on la connaît : un seul événement aléatoire, de probabilité `p`
réglable, dont les deux issues se calculent exactement. Trois familles de prédicteurs y sont comparées à budget égal :
une régression (U-Net), un modèle de diffusion (EDM) et un modèle à jetons discrets (VQ-VAE et Transformer), soit
25 entraînements et 46,6 heures de GPU T4, plus 9,5 heures pour faire planifier un agent dans ces modèles. Le rapport
complet est dans [`rapport/main.pdf`](rapport/main.pdf).

Étude exploratoire : 3 graines par comparaison, écarts donnés avec leurs intervalles de confiance à 95 %.

![La régression dessine le mélange, la diffusion tire une issue](assets/readme/melange_tirage.gif)

Le même état de test vu par deux modèles. L'ennemi rouge va partir à droite (A, probabilité 0,3) ou à gauche (B). La
régression dessine les deux positions à la fois, pondérées 0,3 et 0,7 ; la diffusion choisit l'une ou l'autre. Ce sont leurs
vraies sorties sur les 16 premiers états du jeu de test (graine 0). Sur les 2 000 états, cette régression est floue dans 98 %
des cas, et cette diffusion choisit A dans 33 % de ses images nettes.

## Mesurer le flou

![Situer une prédiction entre les deux futurs](assets/readme/mesurer_flou.gif)

Les deux images possibles A et B se calculent pour chaque état de test. Une prédiction est projetée sur le segment qui les
relie : sa position dit si elle est nette (près de A ou de B) ou floue (entre les deux), sa distance au segment dit si elle
n'est ni l'une ni l'autre (classe « autre » : objet déplacé, bruit). L'erreur quadratique de chaque modèle se compare aussi
à un minimum exact, `p(1−p)‖A−B‖²`, qu'atteint une régression idéale ; un générateur idéal fait le double.

## Résultats

Chiffres à p = 0,3, sur les 2 000 états de test ; « selon la graine » donne la plus petite et la plus grande des trois
valeurs.

| Question | Ce que l'on observe | Chiffres |
|---|---|---|
| La régression produit-elle le mélange des futurs, et les modèles génératifs tranchent-ils ? | la régression dessine le mélange, la diffusion et les jetons tranchent | régression floue dans 96,7 à 98,2 % des cas selon la graine, à 1,01 fois l'erreur minimale ; diffusion à 3 pas nette dans 89,1 à 91,6 % ; jetons jamais flous |
| Un seul pas de diffusion produit-il la moyenne, comme l'observe DIAMOND sur *Boxing* ? | pas sur l'image entière ; à moitié sur la bifurcation | image entière : 0 % d'images floues, 100 % hors des deux futurs, même sans hasard ; rail de l'ennemi : 46 à 53 % de flou |
| Les issues sont-elles tirées avec la bonne fréquence ? | proche de p en moyenne, à quelques points près selon la graine | part de A à 3 pas : 0,327, 0,255 et 0,358 (moyenne 0,313, IC 95 % de 0,18 à 0,44) ; 0,03 à 0,07 pour p = 0,1 (une graine) |
| Un petit dictionnaire de jetons perd-il le petit objet ? | la mesure sature, elle ne départage pas les modèles | rappel de 98 % pour tous les modèles ; de K = 64 à 1 024, les images « autre » passent de 54–73 % à 30–36 % |
| Le flou change-t-il l'estimation d'un risque ? | oui, et le sens dépend du lecteur et de l'horizon | à un pas, lecteur affine : erreur 0,03 pour la régression, 0,16 pour la diffusion ; lecteur à seuil : 0,30 contre 0,17 ; à 5 pas, lecteur affine : 0,32 contre 0,23 |

![Un seul pas d'échantillonnage depuis différents niveaux de bruit](assets/readme/un_pas.gif)

Pourquoi un seul pas de diffusion échoue. Partant d'un bruit de niveau σ, le réseau suit le débruiteur exact (en pointillés)
entre σ = 5 et 10, où l'entraînement l'a beaucoup exposé, puis décroche. L'échantillonneur à un pas part de σ = 80 : sur
2,2 millions d'exemples d'entraînement, on en attend moins de 4 au-dessus de ce niveau. Les très petits σ échouent pour une autre raison : le
point de départ y est trop loin des images bruitées vues à l'entraînement.

![Seize pas imaginés par chaque modèle](assets/readme/seize_pas.gif)

Chaque modèle enchaîne seize prédictions en recevant ses propres images. La régression floute l'ennemi à chaque bifurcation
(un pas sur six) ; la diffusion choisit une issue et la suit, ici l'autre que celle qui s'est réalisée. Pour estimer le risque
de toucher l'ennemi au pas suivant, l'image floue est la meilleure (erreur 0,03) ; cinq pas plus loin, nourrie de ses propres
mélanges, la régression fait moins bien que la diffusion (0,32 contre 0,23). Un planificateur qui choisit ses actions en
imaginant 8 pas dans le modèle touche l'ennemi 0,05 fois par partie avec la régression, pour chacune des trois graines, et
0,10, 0,15 et 0,00 fois avec la diffusion, sur 20 parties : pas d'écart visible avec 3 graines (écart de −0,03, IC 95 % de
−0,22 à +0,16). Les contacts sont rares : un seul contact vaut 0,05 par partie.

Limites principales : un seul jeu très simple, trois graines par comparaison (une seule pour les axes secondaires), et une
mesure du petit objet qui ne départage pas les modèles. Les autres sont dans le rapport.

## Le jeu

Une arène de 64 × 64 pixels vue de dessus. L'agent (bleu) ramasse un petit objet (jaune, +1) en évitant un ennemi (rouge,
−1) qui va et vient sur un rail horizontal ; chaque fois qu'il repasse au centre, soit un pas sur six, il part à droite avec
la probabilité `p`. C'est le seul hasard du jeu. Le carré gris clair est un obstacle mobile entièrement déterministe : il
sert de témoin, puisqu'aucun modèle n'a de raison de le prédire flou, et il peut se poser sur l'agent sans pénalité.

```bash
uv run scripts/play.py                    # jouer : flèches ou ZQSD, espace pour attendre, x pour quitter
uv run scripts/play.py --bot expert       # regarder un bot
```

## Installation

Il faut [uv](https://docs.astral.sh/uv/getting-started/installation/) et Python 3.10 ou plus récent.

```bash
uv sync                          # jeu, données, mesures, analyse et figures (NumPy, SciPy, Matplotlib)
uv sync --extra train            # ajoute PyTorch, pour entraîner et évaluer les modèles
uv run --extra train pytest      # 245 tests, environ 5 minutes
```

Une fois PyTorch installé, un `uv sync` ou un `uv run` sans `--extra train` le désinstalle : garder l'option.

Sous Windows, préfixer les commandes par `PYTHONUTF8=1` (PowerShell : `$env:PYTHONUTF8=1`) : sans cela, les scripts qui
affichent des accents ou des lettres grecques s'arrêtent sur une erreur d'encodage.

## Reproduire les chiffres du rapport (quelques minutes, sans GPU)

Le dossier [`resultats/`](resultats/) contient, pour chacun des 25 entraînements, ses mesures d'évaluation, son journal
d'entraînement et les coordonnées de ses 2 000 prédictions de test, mais pas les poids des réseaux (16 Mo au lieu de
1,2 Go). Tout le rapport s'en déduit :

```bash
uv run scripts/analyze.py --runs resultats/runs --instrument resultats/analyse/instrument.json \
    --decision-instrument resultats/analyse/decision_instrument.json --out resultats/analyse
uv run python rapport/make_figures.py      # figures et tableaux du rapport, depuis resultats/
cd rapport && latexmk -pdf main.tex
```

La première commande recalcule les valeurs par graine, les moyennes et les intervalles de confiance de chaque question
(`resultats/analyse/reponses.json`, résumé lisible dans `resultats/analyse/report.md`) ; la deuxième redonne à l'identique
les figures et tableaux de `rapport/`, et rassemble dans `rapport/figures/chiffres.json` les valeurs citées dans le texte.
Les autres fichiers de `resultats/analyse/` et leur script d'origine sont décrits dans
[`resultats/README.md`](resultats/README.md).

## Tout recalculer (GPU)

```bash
make data                                              # données d'entraînement, validation et test (p = 0 ; 0,1 ; 0,3 ; 0,5)
uv run scripts/smoke_test.py --time                    # tout le code PyTorch sur de minuscules données, et temps par pas
uv run scripts/validate_instrument.py                  # seuil du classifieur et contrôle de l'instrument
uv run scripts/run_plan.py --steps 34800               # les 25 entraînements et leurs évaluations (environ 47 h sur un T4)
uv run scripts/sigma_sweep.py --all                    # diagnostic : un pas de diffusion depuis plusieurs niveaux de bruit
uv run scripts/filmstrip.py --run-id core-regression-p0.30-s0            # seize pas imaginés (figure du rapport)
uv run scripts/filmstrip.py --run-id core-diffusion-p0.30-s0 --n-steps 3
uv run scripts/validate_decision.py --out reports/decision_instrument_50parties.json   # première validation (sans GPU)
uv run scripts/validate_decision.py --games 20 --candidates 32   # validation aux réglages finaux (sans GPU)
uv run scripts/evaluate_decision.py --all              # estimation du risque par les modèles (environ 1 h 20 sur un T4)
uv run scripts/evaluate_decision.py --all --level 2 --games 20 --candidates 32   # planification (environ 9,5 h sur un T4)
uv run scripts/ideal_sigma_reference.py --out reports/reference_sigma.json       # débruiteur exact (sans GPU)
uv run scripts/plan_image_moyenne.py --out reports/planification_image_moyenne.json   # image moyenne exacte (sans GPU)
uv run scripts/where_other.py --runs runs --instrument reports/instrument.json --out reports/repartition_autre.json
uv run scripts/analyze.py                              # valeurs par graine et intervalles, dans reports/
uv run python rapport/make_figures.py --etat .         # figures du rapport depuis runs/ et reports/
```

`run_plan.py` reprend au dernier point de sauvegarde après une interruption et saute les runs terminés ; `--max-hours 10`
arrête proprement une session au bout de 10 heures. Les données se régénèrent à l'identique à partir de leurs graines.
Durées mesurées sur T4 : 2,3 à 2,7 h pour une régression ou une diffusion, environ 1 h pour un modèle à jetons. Un autre
GPU ou une autre version de PyTorch peut faire varier les derniers chiffres d'un run.

## Organisation

```
src/flou/          jeu, bots, données, modèles, entraînement, mesures et analyse
scripts/           les commandes ci-dessus
tests/             245 tests
resultats/         copie légère des résultats de la campagne
rapport/           le rapport (main.tex, main.pdf) et le script qui en refait les figures
assets/readme/     les GIF de ce README
```

## Licences

Aucune licence n'est choisie pour ce dépôt. Le gabarit LaTeX `sleek` (`rapport/packages/`) est sous licence MIT.
