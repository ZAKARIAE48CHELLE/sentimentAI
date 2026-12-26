# Déploiement (Railway) et CI/CD/CT

## Mettre en ligne sur Railway

1. Sur railway.com : **New Project → Deploy from GitHub repo →** ce dépôt.
2. Dans le service, **Settings** :
   - **Root Directory** : `avis-clients`
   - **Branch** : `Production`
   - **Wait for CI** : activé (Railway ne déploie que si GitHub Actions réussit).
3. **Variables** (obligatoires, le conteneur refuse de démarrer sans elles) :

   | Variable | Valeur |
   |---|---|
   | `JWT_SECRET` | une longue chaîne aléatoire (32 caractères au moins) |
   | `ADMIN_PASSWORD` | le mot de passe du compte `admin` |
   | `ANALYST_PASSWORD` | le mot de passe du compte `analyst` (à donner au professeur) |
   | `SEED_DEMO` | `1` pour remplir une base vide avec les avis de démonstration |

4. Facultatif : **New → Database → PostgreSQL**, puis ajouter `DATABASE_URL = ${{Postgres.DATABASE_URL}}`.
   Sans PostgreSQL, les données sont dans SQLite et disparaissent à chaque redéploiement.
5. **Settings → Networking → Generate Domain** : c'est l'adresse à donner.

Les mots de passe ne sont appliqués qu'à la **création** des comptes : sur une base existante, changez-les dans la page Utilisateurs.

En ligne, XLM-R n'est pas disponible (1,1 Go, hors git). Les modèles `sentiment-v2` (actif) et `sentiment-logreg-v2` sont inclus.

## Carte mondiale : ce qui est réel

Les avis de `samples/reviews_cities.csv` ont une ville **attribuée au hasard** (source `demo-villes`). Le classement du
sentiment est fait par le vrai modèle ; la géographie ne veut rien dire. « Analyste IA » est un script à règles, sans LLM.

## CI / CD / CT (`.github/workflows`)

| Fichier | Déclencheur | Rôle |
|---|---|---|
| `ci.yml` | push et pull request | tests de l'API et de l'interface, construction et démarrage de l'image |
| `cd.yml` | push sur `Production` | mêmes tests, puis publication de l'image sur GitHub Container Registry. Railway déploie la branche |
| `ct.yml` | chaque lundi, ou à la main | contrôle qualité du modèle actif ; réentraînement si une adresse de données est fournie |

Le jeu d'entraînement complet n'est pas dans git (DVC sans serveur distant). Pour réentraîner depuis GitHub, ajoutez le
secret `TRAIN_DATA_URL` : un zip contenant `train.csv` et `test.csv`. Le modèle réentraîné est publié comme artefact du
workflow ; il n'est **jamais** mis en production automatiquement.
