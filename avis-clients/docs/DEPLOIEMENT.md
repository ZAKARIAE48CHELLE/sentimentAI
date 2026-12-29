# Déploiement (Cloudflare) et CI/CD/CT

## Mettre en ligne sur Cloudflare (Containers)

Il faut l'offre **Workers Paid** (5 $ par mois) : l'offre gratuite ne fait pas tourner de conteneur.

1. Dashboard Cloudflare → **Workers & Pages** → le Worker relié au dépôt. Son nom doit être `sentimentai`
   (sinon changer `name` dans `wrangler.jsonc`).
2. **Settings → Build** :
   - dépôt : `ZAKARIAE48CHELLE/sentimentAI` ; branche de production : `Production`
   - **Root directory** : `/` (la racine) ; **Deploy command** : `npx wrangler deploy` ; pas de build command.
3. **Settings → Variables and Secrets**, type **Secret** (obligatoires) :

   | Secret | Valeur |
   |---|---|
   | `JWT_SECRET` | une longue chaîne aléatoire (32 caractères au moins) |
   | `ADMIN_PASSWORD` | le mot de passe du compte `admin` |
   | `ANALYST_PASSWORD` | le mot de passe du compte `analyst` (à donner au professeur) |
   | `DATABASE_URL` | facultatif : une base PostgreSQL externe, pour garder les données |

4. Fusionner `develop` → `main` → `Production` : le push sur `Production` lance le déploiement.
5. L'adresse est `https://sentimentai.<votre-compte>.workers.dev`. Après le premier déploiement, attendre quelques minutes.

À savoir : le conteneur s'endort après 30 minutes sans visite. La visite suivante le redémarre (une à quelques
minutes) et, sans `DATABASE_URL`, la base repart des seuls avis de démonstration. Ouvrez l'application avant l'examen.

En ligne, XLM-R n'est pas disponible (1,1 Go, hors git). Les modèles `sentiment-v2` (actif) et `sentiment-logreg-v2` sont inclus.

## Carte mondiale : ce qui est réel

Les avis de `samples/reviews_cities.csv` ont une ville **attribuée au hasard** (source `demo-villes`). Le classement du
sentiment est fait par le vrai modèle ; la géographie ne veut rien dire. « Analyste IA » est un script à règles, sans LLM.

## CI / CD / CT (`.github/workflows`)

| Fichier | Déclencheur | Rôle |
|---|---|---|
| `ci.yml` | push et pull request | tests de l'API et de l'interface, construction et démarrage de l'image |
| `cd.yml` | push sur `Production` | mêmes tests, puis publication de l'image sur GitHub Container Registry. Cloudflare déploie la branche |
| `ct.yml` | chaque lundi, ou à la main | contrôle qualité du modèle actif ; réentraînement si une adresse de données est fournie |

Le jeu d'entraînement complet n'est pas dans git (`train.csv` et `test.csv` ne sont pas non plus dans le Drive de DVC). Pour réentraîner depuis GitHub, ajoutez le
secret `TRAIN_DATA_URL` : un zip contenant `train.csv` et `test.csv`. Le modèle réentraîné est publié comme artefact du
workflow ; il n'est **jamais** mis en production automatiquement.
