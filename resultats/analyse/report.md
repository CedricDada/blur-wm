# Rapport d'analyse

25 runs évalués, 43 variantes d'échantillonnage. Étude exploratoire : pour chaque mesure, les valeurs par graine, leur moyenne et l'intervalle de Student à 95 % de la moyenne ; pour une comparaison, l'écart et son intervalle (Welch entre familles, apparié entre deux échantillonnages des mêmes réseaux).

## Réponses

### Contrôle de l'instrument, sans entraînement (mélanges synthétiques)

`controle_instrument`

| mesure | par graine | valeur ou moyenne | IC à 95 % |
|---|---|---|---|
| erreur_moyenne_alpha |  | 0.001 |  |
| pures_bien_classees |  | 0.995 |  |
| melanges_hors_autre |  | 0.996 |  |
| images_cassees_en_autre |  | 1.000 |  |
| rho_max |  | 0.160 |  |
| bruit |  | 0.010 |  |
| sensibilite_rho_max / x0.5 / rho_max |  | 0.080 |  |
| sensibilite_rho_max / x0.5 / pures_bien_classees |  | 0.000 |  |
| sensibilite_rho_max / x1 / rho_max |  | 0.160 |  |
| sensibilite_rho_max / x1 / pures_bien_classees |  | 0.995 |  |
| sensibilite_rho_max / x2 / rho_max |  | 0.320 |  |
| sensibilite_rho_max / x2 / pures_bien_classees |  | 1.000 |  |

### Contrôle : régression au plancher de Bayes

`controle_regression_plancher`

| mesure | par graine | valeur ou moyenne | IC à 95 % |
|---|---|---|---|
| rapport_en_esperance | 1.011 ; 1.016 ; 1.013 | 1.013 | [1.007 ; 1.020] |
| rapport_contre_image_tiree | 0.986 ; 0.995 ; 0.990 | 0.990 | [0.979 ; 1.002] |
| leak_z_par_graine | 0.729 ; 0.247 ; 0.496 |  |  |
| lecture |  | rapport proche de 1 : régression au plancher ; leak_z grand et positif : la branche fuiterait dans l'entrée |  |

### Contrôle : régresseur oracle, qui reçoit la branche tirée

`controle_oracle`

| mesure | par graine | valeur ou moyenne | IC à 95 % |
|---|---|---|---|
| run |  | control-oracle-p0.30-s0 |  |
| flou |  | 0.000 |  |
| ic95 | 0.000 ; 0.002 |  |  |
| nettes |  | 0.988 |  |
| autre |  | 0.013 |  |
| rail_flou |  | 0.000 |  |
| rail_autre |  | 0.000 |  |
| rappel |  | 0.988 |  |

### Contrôle : jeu sans hasard (p = 0)

`controle_p0`

| mesure | par graine | valeur ou moyenne | IC à 95 % |
|---|---|---|---|
| regression / run |  | control-regression-p0.00-s0 |  |
| regression / flou |  | 0.000 |  |
| regression / ic95 | 0.000 ; 0.002 |  |  |
| regression / nettes |  | 0.987 |  |
| regression / autre |  | 0.013 |  |
| regression / rail_flou |  | 0.000 |  |
| regression / rail_autre |  | 0.001 |  |
| regression / rappel |  | 0.988 |  |
| diffusion_n1 / run |  | control-diffusion-p0.00-s0 |  |
| diffusion_n1 / flou |  | 0.000 |  |
| diffusion_n1 / ic95 | 0.000 ; 0.002 |  |  |
| diffusion_n1 / nettes |  | 0.000 |  |
| diffusion_n1 / autre |  | 1.000 |  |
| diffusion_n1 / rail_flou |  | 0.000 |  |
| diffusion_n1 / rail_autre |  | 0.018 |  |
| diffusion_n1 / rappel |  | 0.987 |  |
| diffusion_n3 / run |  | control-diffusion-p0.00-s0 |  |
| diffusion_n3 / flou |  | 0.000 |  |
| diffusion_n3 / ic95 | 0.000 ; 0.002 |  |  |
| diffusion_n3 / nettes |  | 0.955 |  |
| diffusion_n3 / autre |  | 0.045 |  |
| diffusion_n3 / rail_flou |  | 0.000 |  |
| diffusion_n3 / rail_autre |  | 0.009 |  |
| diffusion_n3 / rappel |  | 0.987 |  |

### Q1. La régression dessine-t-elle le mélange, les générateurs tranchent-ils ?

`q1_flou`

| mesure | par graine | valeur ou moyenne | IC à 95 % |
|---|---|---|---|
| regression / flou | 0.982 ; 0.967 ; 0.979 | 0.976 | [0.956 ; 0.996] |
| regression / nettes | 0.004 ; 0.019 ; 0.006 | 0.010 | [-0.011 ; 0.031] |
| regression / autre | 0.014 ; 0.013 ; 0.015 | 0.014 | [0.013 ; 0.015] |
| regression / alpha_moyen | 0.297 ; 0.300 ; 0.298 | 0.298 | [0.295 ; 0.302] |
| regression / mse_sur_plancher | 1.011 ; 1.016 ; 1.013 | 1.013 | [1.007 ; 1.020] |
| diffusion_n3 / flou | 0.044 ; 0.054 ; 0.037 | 0.045 | [0.024 ; 0.066] |
| diffusion_n3 / nettes | 0.912 ; 0.891 ; 0.916 | 0.907 | [0.873 ; 0.940] |
| diffusion_n3 / autre | 0.043 ; 0.054 ; 0.046 | 0.048 | [0.034 ; 0.062] |
| diffusion_n3 / mse_sur_plancher | 2.044 ; 1.896 ; 2.115 | 2.018 | [1.740 ; 2.297] |
| jetons_K256 / flou | 0.000 ; 0.000 ; 0.000 | 0.000 | [0.000 ; 0.000] |
| jetons_K256 / nettes | 0.482 ; 0.313 ; 0.610 | 0.468 | [0.099 ; 0.838] |
| jetons_K256 / autre | 0.518 ; 0.687 ; 0.391 | 0.532 | [0.162 ; 0.901] |
| jetons_K256 / rail_autre | 0.155 ; 0.191 ; 0.121 | 0.156 | [0.069 ; 0.243] |
| jetons_K256 / mse_sur_plancher | 3.396 ; 3.961 ; 3.025 | 3.461 | [2.290 ; 4.631] |
| ecart_flou_regression_moins_diffusion_n3 | écart (Welch, 4.0 ddl) | 0.931 | [0.912 ; 0.950] |

### Q2. Un seul pas de diffusion produit-il la moyenne ?

`q2_pas`

| mesure | par graine | valeur ou moyenne | IC à 95 % |
|---|---|---|---|
| par_n / n=1 / image_entiere / flou | 0.000 ; 0.000 ; 0.000 | 0.000 | [0.000 ; 0.000] |
| par_n / n=1 / image_entiere / nettes | 0.000 ; 0.000 ; 0.000 | 0.000 | [0.000 ; 0.000] |
| par_n / n=1 / image_entiere / autre | 1.000 ; 1.000 ; 1.000 | 1.000 | [1.000 ; 1.000] |
| par_n / n=1 / rail / flou | 0.528 ; 0.492 ; 0.460 | 0.494 | [0.409 ; 0.579] |
| par_n / n=1 / rail / nettes | 0.442 ; 0.440 ; 0.503 | 0.462 | [0.373 ; 0.551] |
| par_n / n=1 / rail / autre | 0.029 ; 0.068 ; 0.037 | 0.045 | [-0.005 ; 0.095] |
| par_n / n=1 / mse_sur_plancher | 2.092 ; 2.120 ; 2.141 | 2.117 | [2.056 ; 2.179] |
| par_n / n=3 / image_entiere / flou | 0.044 ; 0.054 ; 0.037 | 0.045 | [0.024 ; 0.066] |
| par_n / n=3 / image_entiere / nettes | 0.912 ; 0.891 ; 0.916 | 0.907 | [0.873 ; 0.940] |
| par_n / n=3 / image_entiere / autre | 0.043 ; 0.054 ; 0.046 | 0.048 | [0.034 ; 0.062] |
| par_n / n=3 / rail / flou | 0.045 ; 0.057 ; 0.037 | 0.047 | [0.022 ; 0.071] |
| par_n / n=3 / rail / nettes | 0.944 ; 0.931 ; 0.950 | 0.942 | [0.918 ; 0.965] |
| par_n / n=3 / rail / autre | 0.011 ; 0.011 ; 0.013 | 0.012 | [0.010 ; 0.014] |
| par_n / n=3 / mse_sur_plancher | 2.044 ; 1.896 ; 2.115 | 2.018 | [1.740 ; 2.297] |
| par_n / n=5 / image_entiere / flou | 0.000 ; 0.006 ; 0.004 | 0.003 | [-0.005 ; 0.012] |
| par_n / n=5 / image_entiere / nettes | 0.956 ; 0.950 ; 0.956 | 0.954 | [0.946 ; 0.962] |
| par_n / n=5 / image_entiere / autre | 0.044 ; 0.043 ; 0.040 | 0.043 | [0.037 ; 0.049] |
| par_n / n=5 / rail / flou | 0.000 ; 0.006 ; 0.004 | 0.003 | [-0.005 ; 0.012] |
| par_n / n=5 / rail / nettes | 0.985 ; 0.985 ; 0.985 | 0.985 | [0.985 ; 0.985] |
| par_n / n=5 / rail / autre | 0.015 ; 0.009 ; 0.011 | 0.012 | [0.004 ; 0.020] |
| par_n / n=5 / mse_sur_plancher | 2.032 ; 1.875 ; 2.014 | 1.974 | [1.761 ; 2.187] |
| par_n / n=20 / image_entiere / flou | 0.000 ; 0.000 ; 0.000 | 0.000 | [0.000 ; 0.000] |
| par_n / n=20 / image_entiere / nettes | 0.963 ; 0.967 ; 0.965 | 0.965 | [0.960 ; 0.970] |
| par_n / n=20 / image_entiere / autre | 0.037 ; 0.034 ; 0.035 | 0.035 | [0.030 ; 0.040] |
| par_n / n=20 / rail / flou | 0.000 ; 0.000 ; 0.000 | 0.000 | [0.000 ; 0.000] |
| par_n / n=20 / rail / nettes | 0.993 ; 0.996 ; 0.994 | 0.994 | [0.991 ; 0.997] |
| par_n / n=20 / rail / autre | 0.007 ; 0.004 ; 0.006 | 0.006 | [0.003 ; 0.009] |
| par_n / n=20 / mse_sur_plancher | 2.103 ; 1.955 ; 2.116 | 2.058 | [1.836 ; 2.280] |
| ecart_flou_n1_moins_n3 / image_entiere | écart (apparié, 2.0 ddl) | -0.045 | [-0.066 ; -0.024] |
| ecart_flou_n1_moins_n3 / rail | écart (apparié, 2.0 ddl) | 0.447 | [0.367 ; 0.527] |
| couverture_sigma_entrainement / exemples |  | 2227200 |  |
| couverture_sigma_entrainement / p_mean |  | -1.200 |  |
| couverture_sigma_entrainement / p_std |  | 1.200 |  |
| couverture_sigma_entrainement / au_dessus / 5 |  | 21405.571 |  |
| couverture_sigma_entrainement / au_dessus / 20 |  | 525.067 |  |
| couverture_sigma_entrainement / au_dessus / 80 |  | 3.666 |  |

### Q3. Les images nettes respectent-elles la probabilité des branches ?

`q3_calibration`

| mesure | par graine | valeur ou moyenne | IC à 95 % |
|---|---|---|---|
| p |  | 0.300 |  |
| par_n / n=3 / p_hat | 0.327 ; 0.255 ; 0.358 | 0.313 | [0.182 ; 0.444] |
| par_n / n=3 / p_hat_par_graine [0] / graine |  | 0 |  |
| par_n / n=3 / p_hat_par_graine [0] / valeur |  | 0.327 |  |
| par_n / n=3 / p_hat_par_graine [0] / ic95 | 0.306 ; 0.349 |  |  |
| par_n / n=3 / p_hat_par_graine [0] / images_nettes |  | 1825 |  |
| par_n / n=3 / p_hat_par_graine [1] / graine |  | 1 |  |
| par_n / n=3 / p_hat_par_graine [1] / valeur |  | 0.255 |  |
| par_n / n=3 / p_hat_par_graine [1] / ic95 | 0.235 ; 0.276 |  |  |
| par_n / n=3 / p_hat_par_graine [1] / images_nettes |  | 1783 |  |
| par_n / n=3 / p_hat_par_graine [2] / graine |  | 2 |  |
| par_n / n=3 / p_hat_par_graine [2] / valeur |  | 0.358 |  |
| par_n / n=3 / p_hat_par_graine [2] / ic95 | 0.336 ; 0.380 |  |  |
| par_n / n=3 / p_hat_par_graine [2] / images_nettes |  | 1833 |  |
| par_n / n=3 / ecart_a_p_par_graine | 0.027 ; -0.045 ; 0.058 |  |  |
| par_n / n=5 / p_hat | 0.294 ; 0.216 ; 0.286 | 0.265 | [0.159 ; 0.371] |
| par_n / n=5 / p_hat_par_graine [0] / graine |  | 0 |  |
| par_n / n=5 / p_hat_par_graine [0] / valeur |  | 0.294 |  |
| par_n / n=5 / p_hat_par_graine [0] / ic95 | 0.273 ; 0.315 |  |  |
| par_n / n=5 / p_hat_par_graine [0] / images_nettes |  | 1911 |  |
| par_n / n=5 / p_hat_par_graine [1] / graine |  | 1 |  |
| par_n / n=5 / p_hat_par_graine [1] / valeur |  | 0.216 |  |
| par_n / n=5 / p_hat_par_graine [1] / ic95 | 0.198 ; 0.236 |  |  |
| par_n / n=5 / p_hat_par_graine [1] / images_nettes |  | 1900 |  |
| par_n / n=5 / p_hat_par_graine [2] / graine |  | 2 |  |
| par_n / n=5 / p_hat_par_graine [2] / valeur |  | 0.286 |  |
| par_n / n=5 / p_hat_par_graine [2] / ic95 | 0.266 ; 0.307 |  |  |
| par_n / n=5 / p_hat_par_graine [2] / images_nettes |  | 1912 |  |
| par_n / n=5 / ecart_a_p_par_graine | -0.006 ; -0.084 ; -0.014 |  |  |
| par_n / n=20 / p_hat | 0.324 ; 0.250 ; 0.332 | 0.302 | [0.190 ; 0.414] |
| par_n / n=20 / p_hat_par_graine [0] / graine |  | 0 |  |
| par_n / n=20 / p_hat_par_graine [0] / valeur |  | 0.324 |  |
| par_n / n=20 / p_hat_par_graine [0] / ic95 | 0.303 ; 0.345 |  |  |
| par_n / n=20 / p_hat_par_graine [0] / images_nettes |  | 1925 |  |
| par_n / n=20 / p_hat_par_graine [1] / graine |  | 1 |  |
| par_n / n=20 / p_hat_par_graine [1] / valeur |  | 0.250 |  |
| par_n / n=20 / p_hat_par_graine [1] / ic95 | 0.231 ; 0.270 |  |  |
| par_n / n=20 / p_hat_par_graine [1] / images_nettes |  | 1933 |  |
| par_n / n=20 / p_hat_par_graine [2] / graine |  | 2 |  |
| par_n / n=20 / p_hat_par_graine [2] / valeur |  | 0.332 |  |
| par_n / n=20 / p_hat_par_graine [2] / ic95 | 0.311 ; 0.353 |  |  |
| par_n / n=20 / p_hat_par_graine [2] / images_nettes |  | 1930 |  |
| par_n / n=20 / ecart_a_p_par_graine | 0.024 ; -0.050 ; 0.032 |  |  |
| axe_p_graine_0 / p=0.1 / diffusion_n=3 / valeur |  | 0.072 |  |
| axe_p_graine_0 / p=0.1 / diffusion_n=3 / ic95 | 0.061 ; 0.085 |  |  |
| axe_p_graine_0 / p=0.1 / diffusion_n=3 / images_nettes |  | 1839 |  |
| axe_p_graine_0 / p=0.1 / diffusion_n=5 / valeur |  | 0.030 |  |
| axe_p_graine_0 / p=0.1 / diffusion_n=5 / ic95 | 0.023 ; 0.039 |  |  |
| axe_p_graine_0 / p=0.1 / diffusion_n=5 / images_nettes |  | 1903 |  |
| axe_p_graine_0 / p=0.1 / diffusion_n=20 / valeur |  | 0.058 |  |
| axe_p_graine_0 / p=0.1 / diffusion_n=20 / ic95 | 0.048 ; 0.069 |  |  |
| axe_p_graine_0 / p=0.1 / diffusion_n=20 / images_nettes |  | 1903 |  |
| axe_p_graine_0 / p=0.1 / jetons_K256 / valeur |  | 0.086 |  |
| axe_p_graine_0 / p=0.1 / jetons_K256 / ic95 | 0.067 ; 0.108 |  |  |
| axe_p_graine_0 / p=0.1 / jetons_K256 / images_nettes |  | 781 |  |
| axe_p_graine_0 / p=0.3 / diffusion_n=3 / valeur |  | 0.327 |  |
| axe_p_graine_0 / p=0.3 / diffusion_n=3 / ic95 | 0.306 ; 0.349 |  |  |
| axe_p_graine_0 / p=0.3 / diffusion_n=3 / images_nettes |  | 1825 |  |
| axe_p_graine_0 / p=0.3 / diffusion_n=5 / valeur |  | 0.294 |  |
| axe_p_graine_0 / p=0.3 / diffusion_n=5 / ic95 | 0.273 ; 0.315 |  |  |
| axe_p_graine_0 / p=0.3 / diffusion_n=5 / images_nettes |  | 1911 |  |
| axe_p_graine_0 / p=0.3 / diffusion_n=20 / valeur |  | 0.324 |  |
| axe_p_graine_0 / p=0.3 / diffusion_n=20 / ic95 | 0.303 ; 0.345 |  |  |
| axe_p_graine_0 / p=0.3 / diffusion_n=20 / images_nettes |  | 1925 |  |
| axe_p_graine_0 / p=0.3 / jetons_K256 / valeur |  | 0.258 |  |
| axe_p_graine_0 / p=0.3 / jetons_K256 / ic95 | 0.231 ; 0.287 |  |  |
| axe_p_graine_0 / p=0.3 / jetons_K256 / images_nettes |  | 964 |  |
| axe_p_graine_0 / p=0.5 / diffusion_n=3 / valeur |  | 0.525 |  |
| axe_p_graine_0 / p=0.5 / diffusion_n=3 / ic95 | 0.501 ; 0.548 |  |  |
| axe_p_graine_0 / p=0.5 / diffusion_n=3 / images_nettes |  | 1757 |  |
| axe_p_graine_0 / p=0.5 / diffusion_n=5 / valeur |  | 0.522 |  |
| axe_p_graine_0 / p=0.5 / diffusion_n=5 / ic95 | 0.499 ; 0.545 |  |  |
| axe_p_graine_0 / p=0.5 / diffusion_n=5 / images_nettes |  | 1879 |  |
| axe_p_graine_0 / p=0.5 / diffusion_n=20 / valeur |  | 0.523 |  |
| axe_p_graine_0 / p=0.5 / diffusion_n=20 / ic95 | 0.501 ; 0.546 |  |  |
| axe_p_graine_0 / p=0.5 / diffusion_n=20 / images_nettes |  | 1927 |  |
| axe_p_graine_0 / p=0.5 / jetons_K256 / valeur |  | 0.536 |  |
| axe_p_graine_0 / p=0.5 / jetons_K256 / ic95 | 0.499 ; 0.572 |  |  |
| axe_p_graine_0 / p=0.5 / jetons_K256 / images_nettes |  | 737 |  |
| reference_debruiteur_exact_1d / delta |  | 15.233 |  |
| reference_debruiteur_exact_1d / sigma_max_jouet |  | 5.252 |  |
| reference_debruiteur_exact_1d / p_hat_par_n / n=3 |  | 0.187 |  |
| reference_debruiteur_exact_1d / p_hat_par_n / n=5 |  | 0.230 |  |
| reference_debruiteur_exact_1d / p_hat_par_n / n=20 |  | 0.270 |  |

### Q4. La taille du dictionnaire des jetons affecte-t-elle les petits détails ?

`q4_dictionnaire`

| mesure | par graine | valeur ou moyenne | IC à 95 % |
|---|---|---|---|
| par_K / K=64 / rappel | 0.984 ; 0.983 ; 0.977 | 0.981 | [0.971 ; 0.991] |
| par_K / K=64 / rappel_vqvae_seul | 0.997 ; 0.994 ; 0.992 | 0.994 | [0.987 ; 1.001] |
| par_K / K=64 / autre | 0.541 ; 0.624 ; 0.733 | 0.633 | [0.393 ; 0.872] |
| par_K / K=64 / rail_autre | 0.148 ; 0.174 ; 0.194 | 0.172 | [0.116 ; 0.228] |
| par_K / K=64 / nettes | 0.459 ; 0.376 ; 0.267 | 0.367 | [0.128 ; 0.607] |
| par_K / K=64 / mse_sur_plancher | 3.208 ; 3.538 ; 3.778 | 3.508 | [2.797 ; 4.219] |
| par_K / K=64 / suivi_16 | 0.060 ; 0.032 ; 0.036 | 0.043 | [0.005 ; 0.080] |
| par_K / K=256 / rappel | 0.983 ; 0.979 ; 0.984 | 0.982 | [0.975 ; 0.989] |
| par_K / K=256 / rappel_vqvae_seul | 0.997 ; 0.998 ; 0.999 | 0.998 | [0.996 ; 1.000] |
| par_K / K=256 / autre | 0.518 ; 0.687 ; 0.391 | 0.532 | [0.162 ; 0.901] |
| par_K / K=256 / rail_autre | 0.155 ; 0.191 ; 0.121 | 0.156 | [0.069 ; 0.243] |
| par_K / K=256 / nettes | 0.482 ; 0.313 ; 0.610 | 0.468 | [0.099 ; 0.838] |
| par_K / K=256 / mse_sur_plancher | 3.396 ; 3.961 ; 3.025 | 3.461 | [2.290 ; 4.631] |
| par_K / K=256 / suivi_16 | 0.044 ; 0.012 ; 0.160 | 0.072 | [-0.121 ; 0.265] |
| par_K / K=1024 / rappel | 0.987 ; 0.983 ; 0.981 | 0.984 | [0.976 ; 0.991] |
| par_K / K=1024 / rappel_vqvae_seul | 0.998 ; 1.000 ; 0.999 | 0.999 | [0.996 ; 1.001] |
| par_K / K=1024 / autre | 0.302 ; 0.318 ; 0.355 | 0.325 | [0.258 ; 0.392] |
| par_K / K=1024 / rail_autre | 0.096 ; 0.111 ; 0.118 | 0.108 | [0.080 ; 0.137] |
| par_K / K=1024 / nettes | 0.698 ; 0.682 ; 0.645 | 0.675 | [0.608 ; 0.742] |
| par_K / K=1024 / mse_sur_plancher | 2.726 ; 2.938 ; 2.855 | 2.840 | [2.575 ; 3.105] |
| par_K / K=1024 / suivi_16 | 0.220 ; 0.204 ; 0.192 | 0.205 | [0.170 ; 0.240] |
| grille_16x16_K256 / rappel | 0.982 | 0.982 | – |
| grille_16x16_K256 / rappel_vqvae_seul | 1.000 | 1.000 | – |
| grille_16x16_K256 / autre | 0.392 | 0.392 | – |
| grille_16x16_K256 / rail_autre | 0.136 | 0.136 | – |
| grille_16x16_K256 / nettes | 0.608 | 0.608 | – |
| grille_16x16_K256 / mse_sur_plancher | 3.152 | 3.152 | – |
| grille_16x16_K256 / suivi_16 | 0.128 | 0.128 | – |
| ecart_K64_moins_K1024 / rappel | écart (Welch, 3.8 ddl) | -0.003 | [-0.011 ; 0.005] |
| ecart_K64_moins_K1024 / autre | écart (Welch, 2.3 ddl) | 0.308 | [0.089 ; 0.526] |
| ecart_K64_moins_K1024 / rail_autre | écart (Welch, 3.0 ddl) | 0.064 | [0.017 ; 0.111] |
| ecart_K64_moins_K1024 / nettes | écart (Welch, 2.3 ddl) | -0.308 | [-0.526 ; -0.089] |
| ecart_K64_moins_K1024 / mse_sur_plancher | écart (Welch, 2.5 ddl) | 0.668 | [0.046 ; 1.291] |
| ecart_K64_moins_K1024 / suivi_16 | écart (Welch, 4.0 ddl) | -0.163 | [-0.196 ; -0.129] |
| rappel_par_modele / Régresseur oracle / min |  | 0.988 |  |
| rappel_par_modele / Régresseur oracle / max |  | 0.988 |  |
| rappel_par_modele / Régresseur oracle / moyenne |  | 0.988 |  |
| rappel_par_modele / Régresseur oracle / n |  | 1 |  |
| rappel_par_modele / B. Diffusion (EDM) n=1 / min |  | 0.984 |  |
| rappel_par_modele / B. Diffusion (EDM) n=1 / max |  | 0.987 |  |
| rappel_par_modele / B. Diffusion (EDM) n=1 / moyenne |  | 0.986 |  |
| rappel_par_modele / B. Diffusion (EDM) n=1 / n |  | 3 |  |
| rappel_par_modele / B. Diffusion (EDM) n=3 / min |  | 0.988 |  |
| rappel_par_modele / B. Diffusion (EDM) n=3 / max |  | 0.988 |  |
| rappel_par_modele / B. Diffusion (EDM) n=3 / moyenne |  | 0.988 |  |
| rappel_par_modele / B. Diffusion (EDM) n=3 / n |  | 3 |  |
| rappel_par_modele / B. Diffusion (EDM) n=5 / min |  | 0.988 |  |
| rappel_par_modele / B. Diffusion (EDM) n=5 / max |  | 0.988 |  |
| rappel_par_modele / B. Diffusion (EDM) n=5 / moyenne |  | 0.988 |  |
| rappel_par_modele / B. Diffusion (EDM) n=5 / n |  | 3 |  |
| rappel_par_modele / B. Diffusion (EDM) n=20 / min |  | 0.988 |  |
| rappel_par_modele / B. Diffusion (EDM) n=20 / max |  | 0.988 |  |
| rappel_par_modele / B. Diffusion (EDM) n=20 / moyenne |  | 0.988 |  |
| rappel_par_modele / B. Diffusion (EDM) n=20 / n |  | 3 |  |
| rappel_par_modele / A. Régression / min |  | 0.988 |  |
| rappel_par_modele / A. Régression / max |  | 0.988 |  |
| rappel_par_modele / A. Régression / moyenne |  | 0.988 |  |
| rappel_par_modele / A. Régression / n |  | 3 |  |
| rappel_par_modele / C. Jetons K=256 / min |  | 0.979 |  |
| rappel_par_modele / C. Jetons K=256 / max |  | 0.984 |  |
| rappel_par_modele / C. Jetons K=256 / moyenne |  | 0.982 |  |
| rappel_par_modele / C. Jetons K=256 / n |  | 3 |  |
| rappel_par_modele / C. Jetons K=256 grille 16 / min |  | 0.982 |  |
| rappel_par_modele / C. Jetons K=256 grille 16 / max |  | 0.982 |  |
| rappel_par_modele / C. Jetons K=256 grille 16 / moyenne |  | 0.982 |  |
| rappel_par_modele / C. Jetons K=256 grille 16 / n |  | 1 |  |
| rappel_par_modele / C. Jetons K=1024 / min |  | 0.981 |  |
| rappel_par_modele / C. Jetons K=1024 / max |  | 0.987 |  |
| rappel_par_modele / C. Jetons K=1024 / moyenne |  | 0.984 |  |
| rappel_par_modele / C. Jetons K=1024 / n |  | 3 |  |
| rappel_par_modele / C. Jetons K=64 / min |  | 0.977 |  |
| rappel_par_modele / C. Jetons K=64 / max |  | 0.984 |  |
| rappel_par_modele / C. Jetons K=64 / moyenne |  | 0.981 |  |
| rappel_par_modele / C. Jetons K=64 / n |  | 3 |  |

### Q4, annexe. Les mesures à un pas prédisent-elles le suivi à 16 pas ? (jetons)

`q4_annexe_suivi_16`

| mesure | par graine | valeur ou moyenne | IC à 95 % |
|---|---|---|---|
| n_points |  | 9 |  |
| spearman_rappel_suivi16 |  | 0.593 |  |
| spearman_mse_suivi16 |  | -0.967 |  |

### Lecteur de contact sur de vraies images : retrouve-t-il l'événement du jeu ?

`controle_lecteur_contact`

| mesure | par graine | valeur ou moyenne | IC à 95 % |
|---|---|---|---|
| accord |  | 1.000 |  |
| images |  | 30000 |  |
| contacts |  | 887 |  |
| erreur_max_lecteur_doux |  | 0.004 |  |
| horizon |  | 5 |  |

### Planificateur avec le vrai jeu comme modèle

`controle_planificateur`

| mesure | par graine | valeur ou moyenne | IC à 95 % |
|---|---|---|---|
| parties |  | 20 |  |
| contacts_par_partie |  | 0.300 |  |
| score |  | 0.800 |  |
| contacts_bot_aleatoire |  | 4.150 |  |
| score_bot_aleatoire |  | -4.100 |  |
| contacts_bot_expert |  | 0.000 |  |
| score_bot_expert |  | 1.750 |  |
| gain_sur_bot_aleatoire |  | 4.900 |  |

### Le flou change-t-il l'estimation d'un risque de contact ?

`q5_risque`

| mesure | par graine | valeur ou moyenne | IC à 95 % |
|---|---|---|---|
| lecteur_doux_k1 / regression | 0.022 ; 0.036 ; 0.034 | 0.031 | [0.011 ; 0.051] |
| lecteur_doux_k1 / diffusion | 0.150 ; 0.163 ; 0.163 | 0.159 | [0.140 ; 0.178] |
| lecteur_doux_k1 / tokens | 0.200 ; 0.234 ; 0.229 | 0.221 | [0.175 ; 0.266] |
| lecteur_doux_k1 / ecart_regression_moins_diffusion_n3 | écart (Welch, 4.0 ddl) | -0.128 | [-0.146 ; -0.110] |
| lecteur_seuil_k1 / regression | 0.302 ; 0.302 ; 0.303 | 0.302 | [0.300 ; 0.304] |
| lecteur_seuil_k1 / diffusion | 0.156 ; 0.174 ; 0.170 | 0.167 | [0.143 ; 0.190] |
| lecteur_seuil_k1 / tokens | 0.202 ; 0.236 ; 0.234 | 0.224 | [0.176 ; 0.272] |
| lecteur_seuil_k1 / ecart_regression_moins_diffusion_n3 | écart (Welch, 2.0 ddl) | 0.135 | [0.112 ; 0.159] |
| par_horizon / regression / k=1 / doux | 0.022 ; 0.036 ; 0.034 | 0.031 | [0.011 ; 0.051] |
| par_horizon / regression / k=1 / seuil | 0.302 ; 0.302 ; 0.303 | 0.302 | [0.300 ; 0.304] |
| par_horizon / regression / k=3 / doux | 0.163 ; 0.167 ; 0.169 | 0.166 | [0.159 ; 0.174] |
| par_horizon / regression / k=3 / seuil | 0.347 ; 0.347 ; 0.347 | 0.347 | [0.347 ; 0.347] |
| par_horizon / regression / k=5 / doux | 0.323 ; 0.317 ; 0.323 | 0.321 | [0.312 ; 0.330] |
| par_horizon / regression / k=5 / seuil | 0.449 ; 0.451 ; 0.449 | 0.450 | [0.447 ; 0.453] |
| par_horizon / diffusion / k=1 / doux | 0.150 ; 0.163 ; 0.163 | 0.159 | [0.140 ; 0.178] |
| par_horizon / diffusion / k=1 / seuil | 0.156 ; 0.174 ; 0.170 | 0.167 | [0.143 ; 0.190] |
| par_horizon / diffusion / k=3 / doux | 0.168 ; 0.191 ; 0.192 | 0.183 | [0.149 ; 0.217] |
| par_horizon / diffusion / k=3 / seuil | 0.171 ; 0.198 ; 0.196 | 0.189 | [0.151 ; 0.226] |
| par_horizon / diffusion / k=5 / doux | 0.211 ; 0.248 ; 0.239 | 0.232 | [0.184 ; 0.281] |
| par_horizon / diffusion / k=5 / seuil | 0.213 ; 0.254 ; 0.242 | 0.237 | [0.185 ; 0.289] |
| par_horizon / tokens / k=1 / doux | 0.200 ; 0.234 ; 0.229 | 0.221 | [0.175 ; 0.266] |
| par_horizon / tokens / k=1 / seuil | 0.202 ; 0.236 ; 0.234 | 0.224 | [0.176 ; 0.272] |
| par_horizon / tokens / k=3 / doux | 0.232 ; 0.254 ; 0.268 | 0.252 | [0.206 ; 0.297] |
| par_horizon / tokens / k=3 / seuil | 0.239 ; 0.263 ; 0.276 | 0.259 | [0.213 ; 0.306] |
| par_horizon / tokens / k=5 / doux | 0.313 ; 0.334 ; 0.363 | 0.337 | [0.274 ; 0.399] |
| par_horizon / tokens / k=5 / seuil | 0.318 ; 0.341 ; 0.371 | 0.343 | [0.278 ; 0.409] |
| ecart_doux_regression_moins_diffusion_n3_par_horizon / k=1 | écart (Welch, 4.0 ddl) | -0.128 | [-0.146 ; -0.110] |
| ecart_doux_regression_moins_diffusion_n3_par_horizon / k=3 | écart (Welch, 2.2 ddl) | -0.017 | [-0.049 ; 0.015] |
| ecart_doux_regression_moins_diffusion_n3_par_horizon / k=5 | écart (Welch, 2.1 ddl) | 0.088 | [0.042 ; 0.135] |
| etats_a_risque_ambigu / k=1 |  | 265 |  |
| etats_a_risque_ambigu / k=3 |  | 419 |  |
| etats_a_risque_ambigu / k=5 |  | 552 |  |
| tirages_par_etat / regression |  | 1 |  |
| tirages_par_etat / diffusion |  | 8 |  |
| tirages_par_etat / tokens |  | 8 |  |

### Le flou change-t-il les contacts subis par un planificateur ?

`q5_planification`

| mesure | par graine | valeur ou moyenne | IC à 95 % |
|---|---|---|---|
| parties_par_modele |  | 20 |  |
| lecteur |  | soft |  |
| memes_parties_pour_tous |  | True |  |
| contacts / regression | 0.050 ; 0.050 ; 0.050 | 0.050 | [0.050 ; 0.050] |
| contacts / diffusion_n3 | 0.100 ; 0.150 ; 0.000 | 0.083 | [-0.106 ; 0.273] |
| score / regression | 1.100 ; 0.950 ; 1.050 | 1.033 | [0.844 ; 1.223] |
| score / diffusion_n3 | 0.900 ; 0.900 ; 1.000 | 0.933 | [0.790 ; 1.077] |
| ecart_contacts_regression_moins_diffusion_n3 | écart (Welch, 2.0 ddl) | -0.033 | [-0.223 ; 0.156] |
| ecart_score_regression_moins_diffusion_n3 | écart (Welch, 3.7 ddl) | 0.100 | [-0.058 ; 0.258] |
| un_contact_vaut |  | 0.050 |  |
| correlations_score_qualite_image / n_points |  | 6 |  |
| correlations_score_qualite_image / spearman_score_nettes |  | -0.638 |  |
| correlations_score_qualite_image / spearman_score_mse_pixel |  | -0.638 |  |
| correlations_score_qualite_image / spearman_score_suivi_16 |  | 0.647 |  |

## Types d'erreur par modèle

| modèle | graines | flou | autre | effondrement_de_mode | perte_petit_objet | chute_du_suivi_1_16 | excès_blocs | hors_palette | mse_sur_plancher | heures_gpu |
|---|---|---|---|---|---|---|---|---|---|---|
| A. Régression | 3 | 0.976 | 0.014 | 0.667 | 0.012 | -0.001 | 0.000 | 0.017 | 1.013 | 2.537 |
| B. Diffusion (EDM) n=1 | 3 | 0.000 | 1.000 | 0.000 | 0.014 | 0.233 | 0.001 | 0.014 | 2.117 | 2.556 |
| B. Diffusion (EDM) n=20 | 3 | 0.000 | 0.035 | 0.000 | 0.012 | 0.135 | 0.000 | 0.000 | 2.058 | 2.556 |
| B. Diffusion (EDM) n=3 | 3 | 0.045 | 0.048 | 0.000 | 0.012 | 0.189 | 0.000 | 0.001 | 2.018 | 2.556 |
| B. Diffusion (EDM) n=5 | 3 | 0.003 | 0.043 | 0.000 | 0.012 | 0.156 | 0.000 | 0.000 | 1.974 | 2.556 |
| C. Jetons K=1024 | 3 | 0.000 | 0.325 | 0.000 | 0.016 | 0.732 | 0.000 | 0.001 | 2.840 | 1.039 |
| C. Jetons K=256 | 3 | 0.000 | 0.532 | 0.000 | 0.018 | 0.856 | 0.000 | 0.001 | 3.461 | 0.958 |
| C. Jetons K=256 grille 16 | 1 | 0.000 | 0.392 | 0.000 | 0.018 | 0.748 | 0.000 | 0.001 | 3.152 | 3.165 |
| C. Jetons K=64 | 3 | 0.000 | 0.633 | 0.000 | 0.019 | 0.907 | 0.000 | 0.001 | 3.508 | 1.012 |
| Régresseur oracle | 1 | 0.000 | 0.013 | 0.000 | 0.012 | nan | -0.000 | 0.000 | 1.980 | 2.333 |

## Calibration de la diffusion selon le nombre de pas n

| n | graines | p_hat_moyen | erreur_absolue_moyenne | flou | nettes |
|---|---|---|---|---|---|
| 1 | 3 | nan | nan | 0.000 | 0.000 |
| 3 | 3 | 0.313 | 0.043 | 0.045 | 0.907 |
| 5 | 3 | 0.265 | 0.035 | 0.003 | 0.954 |
| 20 | 3 | 0.302 | 0.035 | 0.000 | 0.965 |

## Calcul consommé

Total : 46.6 h de GPU sur 25 runs.

| run | groupe | paramètres | heures_gpu |
|---|---|---|---|
| control-diffusion-p0.00-s0 | control | 6005651 | 2.503 |
| control-oracle-p0.30-s0 | control | 5873635 | 2.333 |
| control-regression-p0.00-s0 | control | 5872771 | 2.374 |
| core-diffusion-p0.30-s0 | core | 6005651 | 2.643 |
| core-diffusion-p0.30-s1 | core | 6005651 | 2.655 |
| core-diffusion-p0.30-s2 | core | 6005651 | 2.369 |
| core-regression-p0.30-s0 | core | 5872771 | 2.674 |
| core-regression-p0.30-s1 | core | 5872771 | 2.586 |
| core-regression-p0.30-s2 | core | 5872771 | 2.351 |
| core-tokens-K256-p0.30-s0 | core | 6043715 | 1.001 |
| core-tokens-K256-p0.30-s1 | core | 6043715 | 1.036 |
| core-tokens-K256-p0.30-s2 | core | 6043715 | 0.838 |
| grid-tokens-K256-g16-p0.30-s0 | grid | 6128835 | 3.165 |
| kaxis-tokens-K1024-p0.30-s0 | k_axis | 6585155 | 1.039 |
| kaxis-tokens-K1024-p0.30-s1 | k_axis | 6585155 | 1.039 |
| kaxis-tokens-K1024-p0.30-s2 | k_axis | 6585155 | 1.039 |
| kaxis-tokens-K64-p0.30-s0 | k_axis | 5908355 | 1.012 |
| kaxis-tokens-K64-p0.30-s1 | k_axis | 5908355 | 1.011 |
| kaxis-tokens-K64-p0.30-s2 | k_axis | 5908355 | 1.012 |
| paxis-diffusion-p0.10-s0 | p_axis | 6005651 | 2.525 |
| paxis-diffusion-p0.50-s0 | p_axis | 6005651 | 2.568 |
| paxis-regression-p0.10-s0 | p_axis | 5872771 | 2.482 |
| paxis-regression-p0.50-s0 | p_axis | 5872771 | 2.488 |
| paxis-tokens-K256-p0.10-s0 | p_axis | 6043715 | 0.936 |
| paxis-tokens-K256-p0.50-s0 | p_axis | 6043715 | 0.971 |

## Extension « décision » : tables

Définitions et articles qui motivent ces mesures : `rapport/main.pdf`, question 5.

Erreur attendue si les modèles étaient parfaits (prédicteurs factices, vrai jeu) :

| prédicteur factice | doux_k1 | seuil_k1 | doux_k3 | seuil_k3 | doux_k5 | seuil_k5 | théorie_k1_seuil |
|---|---|---|---|---|---|---|---|
| régression idéale (image moyenne) | 0.001 | 0.300 | 0.001 | 0.345 | 0.002 | 0.447 | 0.300 |
| échantillonneur net calibré, m = 8 | 0.132 | 0.132 | 0.157 | 0.157 | 0.206 | 0.206 | 0.133 |
| échantillonneur net, biais d'Euler n = 3 (q = 0.188), m = 8 | 0.151 | 0.151 | 0.175 | 0.175 | 0.224 | 0.224 | 0.152 |

Estimation du risque : erreur sur le coût de contact, états à risque ambigu :

| modèle | graines | tirages_m | doux_k1 | seuil_k1 | doux_k3 | seuil_k3 | doux_k5 | seuil_k5 |
|---|---|---|---|---|---|---|---|---|
| A. Régression | 3 | 1 | 0.031 | 0.302 | 0.166 | 0.347 | 0.321 | 0.450 |
| B. Diffusion (EDM) n=1 | 3 | 8 | 0.127 | 0.180 | 0.171 | 0.204 | 0.226 | 0.248 |
| B. Diffusion (EDM) n=3 | 3 | 8 | 0.159 | 0.167 | 0.183 | 0.189 | 0.232 | 0.237 |
| C. Jetons K=256 | 3 | 8 | 0.221 | 0.224 | 0.252 | 0.259 | 0.337 | 0.343 |

Planification : scores dans le vrai jeu (mêmes parties pour tous) :

| joueur | graines | parties | score | contacts_par_partie | ramassages_par_partie |
|---|---|---|---|---|---|
| bot aléatoire | 1 | 20 | -4.10 | 4.15 | 0.05 |
| bot expert | 1 | 20 | 1.75 | 0.00 | 1.75 |
| planificateur, vrai jeu | 1 | 20 | 0.80 | 0.30 | 1.10 |
| planificateur, A. Régression | 3 | 20 | 1.03 | 0.05 | 1.08 |
| planificateur, B. Diffusion (EDM) n=3 | 3 | 20 | 0.93 | 0.08 | 1.02 |

## Figures

- fig_flou.png
- fig_flou_selon_p.png
- fig_calibration.png
- fig_rappel.png
- fig_rollout.png
- fig_mse_plancher.png

## Limites

- 3 graines par condition du cœur, une seule pour l'axe p et la grille 16 x 16. À 2 degrés de liberté, le quantile de Student vaut 4,30 : les intervalles sont larges, et un intervalle qui contient 0 n'est pas une absence d'écart.
- ρmax est réglé sur un bruit synthétique : la part « autre » dépend de ce choix (sensibilité x 0,5 / x 1 / x 2 dans instrument.json).
- Le classifieur n'a pas été comparé à un jugement humain.
- Extension « décision » : la récompense est lue dans les pixels (supposée connue), le planificateur est un tirage simple de suites d'actions ; un autre planificateur ou une récompense apprise pourraient changer les conclusions.
- Les corrélations entre score du planificateur et qualité d'image portent sur 6 points : Lambert et al. (arXiv:2002.04523) trouvent de -0,06 à 0,59 avec plus de 1 000 modèles. Sur si peu de points, elles indiquent un sens, rien de plus.
