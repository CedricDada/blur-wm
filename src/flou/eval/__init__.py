"""Instruments de mesure du projet (NumPy seulement : aucune dépendance à PyTorch).

classifier   classifieur contrefactuel (α̂, ρ), contrôle de l'instrument, réglage de ρmax
stats        intervalles binomiaux, description par graine, écarts entre familles (Welch ou apparié), puissance
probe        sonde analytique de position (référence pour la sonde apprise)
recall       rappel du petit objet, objets hallucinés, artefacts (hors palette, blocs)
predictors   interface commune `Predictor` / `Batch`
baselines    image suivante = image courante
fakes        prédicteurs factices dont la bonne réponse est connue (bancs d'essai)
evaluate     évaluation sur le jeu de test de bifurcation, MSE contre plancher de Bayes, contrôles
rollout      rollouts de 16 pas : suivi de l'agent, rappel, dérive

Extension « décision » (guidée par PETS, PlaNet et Objective Mismatch) :
decision             lecteur de contact, coût exact, erreur d'estimation du risque
planning             planificateur par tirage de suites d'actions dans le modèle
decision_instrument  contrôles du lecteur et du planificateur, valeurs attendues « si les modèles étaient parfaits »
decision_analysis    réponses descriptives sur le risque et la planification, tables
"""
