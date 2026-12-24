# Tableau de résultats des tests (T1–T8)

> Brouillon correspondant à la **Section 7.3 (page 12)** du cahier des charges (`Cahier_des_charges_Classification_Intelligente_Avis_Clients.pdf`).
> Les résultats ci-dessous reflètent l'exécution réelle sur le prototype (`avis-clients`).

| Test | Scénario | Résultat attendu | Résultat obtenu | Observation |
|---|---|---|---|---|
| **T1** | Avis positif | Classe `positif` | Validé (`pytest` : `test_auth_predict.py::test_t1_*`, `test_real_model.py`) | Prédiction correcte avec scores normalisés et niveau de confiance. |
| **T2** | Avis négatif | Classe `negatif` | Validé (`pytest` : `test_auth_predict.py::test_t2_*`, `test_real_model.py`) | Prédiction correcte avec scores normalisés et niveau de confiance. |
| **T3** | Avis neutre | Classe `neutre` | Limite connue sur le français (voir `docs/EVALUATION.md`) | Le corpus français d'entraînement ne contient pas de classe neutre ; les phrases françaises neutres tendent à être classées `positif`. |
| **T4** | Import CSV mixte (valides + invalides) | Lignes valides importées, erreurs signalées | Validé (`pytest` : `test_batch.py::test_t4_mixed_csv`) | Les lignes invalides sont rapportées avec leur numéro de ligne et ignorées sans bloquer le lot. |
| **T5** | Lot volumineux (limite autorisée) | Traitement contrôlé ou erreur 413 | Validé (`pytest` : `test_batch.py::test_t5_*` + import live de 8 000 tweets en 2,6 s) | Limites de 5 Mo et 10 000 lignes appliquées avant traitement (`HTTP 413` au-delà). |
| **T6** | Synthèse LLM sans données suffisantes | Le LLM signale les limites sans inventer | **Hors périmètre** | La partie LLM est explicitement exclue du périmètre dans `CONTRACT.md` et `README.md`. |
| **T7** | Simulation +10 % d'avis négatifs | Résultats cohérents sans modifier les données réelles | Validé (`pytest` : `test_t7_simulate_more_negative` + API live : `8 000 → 8 800`, `Δ négatif = +3,12 pp`) | Données observées inchangées avant/après (`total = 8 000`, `indice = -43,58`). Scénario stocké séparément dans `twin_scenarios`. |
| **T8** | Accès à l'historique sans autorisation | Accès refusé (`401` / `403`) | Validé (`pytest` : `test_history_admin.py::test_t8_*`) | `401` sans jeton JWT ; `403` pour un `analyst` demandant `scope=all` ou les lignes d'un autre utilisateur. |

## Tests complémentaires Digital Twin (hors T1–T8)

- **Projection (`GET /digital-twin/forecast`)** : testée sur 8 jours réels (`backtest` contre référence naïve + `422 INSUFFICIENT_HISTORY` si < 5 périodes).
- **Alertes (`GET /digital-twin/alerts`)** : seuils avec intervalle de Wilson à 95 % et détection d'anomalies (`z`-test itératif + `adjusted_p_value` Benjamini–Hochberg).
- **6 types de simulations** : `add_reviews`, `shift_share`, `reach_target`, `model_counterfactual` (échantillonnage déterministe trié), `inject_reviews` (modèle actif `sentiment-v2` chargé), `monte_carlo` (vectorisé, reproductible avec graine fixe).
- **Traçabilité** : `/history`, `/diff`, `/scenarios/compare`, `/scenarios/{id}/rerun` et contrôle d'accès sur `DELETE /scenarios/{id}`.
