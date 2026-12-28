# SentimentAI — Comparaison simple de tous nos modèles

Ce document résume **tous les modèles** disponibles dans `avis-clients/models/` pour pouvoir discuter facilement avec l'équipe et choisir la meilleure option selon le besoin (**précision maximale** vs **vitesse CPU / déploiement léger**).

> **Modèle actif actuel :** `sentiment-xlmr-v3`  
> **Meilleure alternative légère (CPU) :** `sentiment-ensemble-v4` (`30% sentiment-v4` + `70% sentiment-logreg-v4`)

---

## 1. Vue d'ensemble (tableau rapide)

| Modèle | Famille | `test.csv` F1 *(général)* | `amazon_bal` F1 *(FR/EN)* | `arabizi` F1 *(Darija latin)* | `unseen_vocab` F1 | `neutre FR` recall | `neutre DA` recall | Vitesse |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`sentiment-xlmr-v3`** ⭐ | Transformer (GPU) | **0.8733** *(Acc 87.2%)* | **0.7089** | 0.6546 *(Acc 78.9%)* | 0.7594 | 79.5% | 89.0% | Lent sur CPU / rapide GPU |
| **`sentiment-xlmr-v2`** | Transformer (GPU) | 0.8583 *(Acc 86.0%)* | 0.7028 | — | — | **79.6%** | **90.5%** | Lent sur CPU / rapide GPU |
| **`sentiment-xlmr-v1`** | Transformer (GPU) | 0.8616 *(Acc 86.0%)* | — | — | — | — | — | Lent sur CPU / rapide GPU |
| **`sentiment-ensemble-v4`** ⚡ | Soft-vote CPU (30/70) | 0.7745 | 0.6361 | **0.6592** | 0.7731 | 63.9% | 87.2% | Rapide (CPU) |
| **`sentiment-logreg-v4`** | LogReg + TF-IDF | 0.7640 | 0.6221 | 0.6569 | 0.7508 | 70.1% | 88.3% | Très rapide (CPU) |
| **`sentiment-v4`** | SVM + TF-IDF | 0.7590 | 0.6040 | 0.5953 | **0.8034** | 24.5% | 77.7% | Très rapide (CPU) |
| **`sentiment-logreg-v2`** | LogReg + TF-IDF | 0.7818 | — | 0.6578 | 0.7838 | 5.4%\* | 21.2%\* | Très rapide (CPU) |
| **`sentiment-v2`** | SVM + TF-IDF | 0.8028 | 0.4275 | 0.6045 | 0.7663 | 0.0% | 5.1% | Très rapide (CPU) |
| **`sentiment-v1`** | SVM + TF-IDF | 0.8041 | — | 0.4851 | 0.4837 | 2.5%\* | 5.3%\* | **Le plus rapide (2 ms)** |
| **`sentiment-logreg-v1`** | LogReg + TF-IDF | 0.7810 | — | — | — | — | — | Très rapide (CPU) |

*\*`v1` et `logreg-v2` ont été mesurés sur un premier échantillon neutre ; les chiffres `v2`, `v4`, `ensemble-v4`, `xlmr-v2` et `xlmr-v3` sont 100% **non vus / leak-free**.*

---

## 2. L'histoire en 3 étapes (pourquoi on a plusieurs versions)

1. **Génération `v1` (baseline)** : premiers modèles multilingues (EN, FR, Darija arabe).  
   → *Problème :* ne comprennent pas la **Darija en lettres latines (arabizi)** (`9`, `7`, `3`, etc.) ni les avis **neutres** FR/Darija.
2. **Génération `v2` (fix arabizi)** : ajout de `normalize_v2`, ~19 700 avis arabizi translittérés et lexique Darija.  
   → *Problème :* toujours presque aveugle aux avis **neutres français (0%) et Darija (5%)**.
3. **Génération `v4` / `ensemble-v4` / `xlmr-v3` (fix neutres + arabizi, split leak-free)** : ajout d'Amazon équilibré (FR/EN), neutres Darija et feedback utilisateur — avec un vrai jeu de test séparé pour des scores **honnêtes**.

---

## 3. Détail de chaque modèle (Points positifs / Points négatifs)

### A. Modèles Deep Learning (`XLM-RoBERTa`, fine-tunés)

#### `sentiment-xlmr-v3` ⭐ *(Modèle actif actuel)*
- **C'est quoi :** `xlm-roberta-base` fine-tuné **2 époques** sur **434 761 avis** (données de base + arabizi + Amazon équilibré FR/EN + neutres Darija + feedback).
- **Points positifs :**
  - **#1 global** sur `test.csv` (**87.33% Macro F1**, **87.21% Accuracy**) et **#1 sur Amazon FR/EN** (**70.89% F1**).
  - Excellent sur les **neutres** : **79.5%** en français et **89.0%** en Darija.
  - **Comprend l'arabizi** (`"had lproduit zwin bzaf"` → `positif` 76.9%, `arabizi_test` **78.9% Accuracy**).
  - Comprend le contexte, la négation et les phrases longues mieux que tous les modèles TF-IDF.
- **Points négatifs :**
  - **Lourd (~1.1 Go)** et plus lent sur CPU (beaucoup plus confortable avec un GPU en production).
  - Plus coûteux à héberger sur un petit serveur sans GPU.
  - Peut encore se tromper sur certains neutres français très courts (ex. *"service moyen, ni bon ni mauvais"*).

#### `sentiment-xlmr-v2`
- **C'est quoi :** `xlm-roberta-base` fine-tuné **1 époque** sur **413 180 avis** (*sans* `arabizi_train.csv`).
- **Points positifs :**
  - Très bon sur `test.csv` (`85.83% F1`), Amazon (`70.28% F1`) et neutres (`79.6%` FR / `90.5%` Darija).
- **Points négatifs :**
  - **Faible sur l'arabizi** (ex. `"had lproduit zwin bzaf"` classé `neutre` à 93.2%) car il n'a pas vu `arabizi_train.csv`.
  - Dépassé par `sentiment-xlmr-v3`.

#### `sentiment-xlmr-v1`
- **C'est quoi :** Premier `xlm-roberta-base` fine-tuné **1 époque** uniquement sur `train.csv` (données `v1`).
- **Points positifs :**
  - Très bonne précision sur `test.csv` d'origine (`86.16% F1`).
- **Points négatifs :**
  - Pas d'arabizi `v2`, pas de nouveaux neutres FR/Darija ni de feedback.
  - Dépassé par `sentiment-xlmr-v3`.

---

### B. Modèles rapides & légers (`TF-IDF` sur CPU)

#### `sentiment-ensemble-v4` ⚡ *(Meilleure option légère / CPU)*
- **C'est quoi :** **Soft voting** pondéré = **30% `sentiment-v4` (SVM) + 70% `sentiment-logreg-v4` (LogReg)**.
- **Points positifs :**
  - **Tourne 100% sur CPU**, très rapide et léger.
  - **#1 sur `arabizi_test` F1 (`0.6592`)** — même devant `xlmr-v3` en Macro F1 !
  - Bon équilibre partout : Amazon (`0.6361`), neutres FR (`63.9%`), neutres Darija (`87.2%`), `unseen_vocab` (`0.7731`).
  - Pas de poids dupliqués sur disque (réutilise `v4` et `logreg-v4`).
- **Points négatifs :**
  - Moins précis que `sentiment-xlmr-v3` sur les nuances de langue (`general` `0.7745` vs `0.8733`).
  - Un peu plus lent qu'un seul modèle TF-IDF car il interroge 2 modèles.

#### `sentiment-logreg-v4`
- **C'est quoi :** Logistic Regression + TF-IDF entraîné en mode leak-free sur le mix `v4` + arabizi + neutres.
- **Points positifs :**
  - Meilleur **modèle CPU seul** pour les neutres (`70.1%` FR / `88.3%` Darija) et l'arabizi (`0.6569`).
  - Très rapide et léger.
- **Points négatifs :**
  - Légère baisse sur `test.csv` (`0.7640`) et `unseen_vocab` (`0.7508`) comparé à `sentiment-ensemble-v4`.

#### `sentiment-v4` (SVM)
- **C'est quoi :** LinearSVC calibré + TF-IDF entraîné sur le même mix leak-free `v4`.
- **Points positifs :**
  - **#1 de tous les modèles sur `unseen_vocab` (`0.8034`)** (mots arabizi jamais vus).
  - Bon sur neutres Darija (`77.7%`).
- **Points négatifs :**
  - Encore trop timide sur les **neutres français (`24.5%`)**.
  - Moins bon que `logreg-v4` et `ensemble-v4` sur `arabizi_test` (`0.5953`).

#### `sentiment-v2` (SVM) & `sentiment-logreg-v2`
- **C'est quoi :** Ancienne génération `origin/main` (avec fix arabizi, mais **sans** Amazon équilibré ni neutres Darija).
- **Points positifs :**
  - `sentiment-v2` garde un bon score sur `test.csv` (`0.8028`) et est très rapide (`2.6 ms`).
  - `sentiment-logreg-v2` est solide sur arabizi (`0.6578`) et mots inconnus (`0.7838`).
- **Points négatifs :**
  - **Quasi aveugles aux vrais neutres français (`0.0%`–`5.4%`) et Darija (`5.1%`–`21.2%`)**.

#### `sentiment-v1` (SVM) & `sentiment-logreg-v1`
- **C'est quoi :** Tout premiers modèles baseline (TF-IDF simple, **sans** arabizi ni neutres supplémentaires).
- **Points positifs :**
  - **`sentiment-v1`** est le **plus rapide** (`2.0 ms`) et bon sur `test.csv` (`0.8041`).
  - Utiles comme point de comparaison historique.
- **Points négatifs :**
  - **Échouent sur l'arabizi** (`0.485`) et sur les **neutres FR/Darija**.

---

## 4. Recommandation pour la discussion d'équipe

| Scénario | Modèle recommandé | Pourquoi |
| --- | --- | --- |
| **Démo / Meilleure qualité possible** | **`sentiment-xlmr-v3`** *(actif)* | Meilleur score global (`87.3%`), meilleur sur FR/EN/Darija/neutres, comprend l'arabizi. |
| **Serveur léger sans GPU (coût minimal)** | **`sentiment-ensemble-v4`** | Léger, rapide sur CPU, #1 sur `arabizi_test` F1 et bon sur les neutres FR/Darija. |
| **Garder un modèle de secours ultra-simple** | **`sentiment-logreg-v4`** | Un seul fichier léger sur CPU avec de bons scores neutres et arabizi. |
| **Modèles anciens qu'on pourrait archiver** | `v1`, `logreg-v1`, `xlmr-v1`, `xlmr-v2` | Dépassés par `sentiment-xlmr-v3` et `sentiment-ensemble-v4` (utile seulement pour l'historique). |
