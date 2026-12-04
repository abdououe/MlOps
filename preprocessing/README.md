# Features temporelles OPCVM

Le CSV produit par `extractor.py` reste la source consolidée en format long.
Le module `features.py` le lit sans le modifier et écrit un fichier séparé,
`data/processed/opcvm_features.csv` par défaut.

```powershell
.\.venv\Scripts\python.exe -m preprocessing.features
```

Pour choisir les fichiers et les fenêtres historiques :

```powershell
.\.venv\Scripts\python.exe -m preprocessing.features `
  --input data/processed/opcvm_consolide.csv `
  --output data/processed/opcvm_features.csv `
  --windows 4 8 13
```

Les fenêtres sont exprimées en observations précédentes de la série, pas en
jours. Pour chaque série date/catégorie/tableau/indicateur, le fichier ajoute
la valeur précédente, les variations absolue et en pourcentage, le délai depuis
l'observation antérieure et des statistiques glissantes (moyenne, écart-type,
médiane, MAD et score robuste). Les statistiques glissantes sont décalées d'une
observation : la semaine évaluée n'entre pas dans son propre historique. Le
score robuste n'est calculé qu'avec au moins trois observations historiques et
une MAD non nulle.

Une ligne `flux_net` est ajoutée lorsque les souscriptions et rachats sont tous
deux disponibles pour la même date et catégorie. La colonne
`flux_net_pct_actif_precedent` rapporte ce flux à l'actif net observé
précédemment pour la même catégorie. Les pourcentages ne sont pas définis si
l'actif précédent est nul ou absent.

Les observations dupliquées pour une même date, catégorie, tableau et
indicateur, ainsi que les dates ou valeurs invalides, interrompent le traitement
avec une erreur explicite.

## Actualisation CKAN jusqu'en 2025

Le script suivant interroge CKAN, télécharge les ressources Excel disponibles
pour chaque année, extrait les archives ZIP si CKAN ne fournit pas de fichiers
Excel individuels, puis reconstruit les données, features et rapports :

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m preprocessing.refresh_ammc
```

Par défaut, la période est 2017–2025 et les fichiers bruts sont conservés dans
`OPCVM_YYYY`. Le téléchargement est réexécutable : les ressources déjà
présentes et de taille attendue ne sont pas retéléchargées. Le script s'arrête
si un classeur ne peut pas être extrait, si une année n'a pas d'observations
ou si des doublons ont des valeurs contradictoires. Les doublons identiques
issus de fichiers qui se recouvrent sont réduits à une seule observation. Les
ressources Excel sont téléchargées en parallèle (jusqu'à trois à la fois) et
les erreurs réseau temporaires sont retentées automatiquement.

Pour retraiter les fichiers locaux sans interroger CKAN :

```powershell
.\.venv\Scripts\python.exe -m preprocessing.refresh_ammc --skip-download
```

Le parseur prend en charge les dates `JJ-MM-AAAA`, `JJ.MM.AAAA`, `JJMMAAAA`,
`JJMMAA` et les séparateurs mixtes rencontrés dans les noms de ressources. Il
reconnaît aussi les classeurs XLSX que CKAN a publiés avec une extension `.xls`.

## Benchmark de détection

Installer les dépendances puis lancer le benchmark :

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m ml.benchmark
```

Chaque exécution crée une run récapitulative dans l'expérience MLflow
`marocfinwatch-opcvm` (stockée dans `mlflow.db`, avec les artefacts dans
`mlruns/` par défaut), ainsi qu'une run de comparaison distincte pour chaque
algorithme évalué. Les runs de comparaison portent la métrique F1, la précision,
le rappel et le taux d'alertes dans des champs communs, ce qui facilite leur
comparaison dans l'interface MLflow. Elles servent uniquement à visualiser les
résultats du benchmark : elles ne remplacent pas et ne publient pas de modèle de
production. La run récapitulative conserve la configuration, les métriques
agrégées et les CSV du benchmark et des prédictions.
Le pipeline complet `preprocessing.refresh_ammc` journalise également sa run.
Pour ouvrir l'interface locale :

```powershell
.\.venv\Scripts\python.exe -m mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root .\mlruns --host 127.0.0.1 --port 5000
```

Une URI distante peut être choisie avec `--tracking-uri` ou la variable
d'environnement `MLFLOW_TRACKING_URI`; `--experiment-name` permet de changer
l'expérience. Les métriques enregistrées sont des moyennes par série et
reposent sur des anomalies artificielles. Cette étape suit les expériences et
leurs résultats; elle ne publie pas encore de modèle au Model Registry, car le
benchmark entraîne des modèles séparés pour chaque série.

Le benchmark compare une règle MAD, Isolation Forest, Local Outlier Factor,
One-Class SVM, K-Means par distance aux centroïdes et Random Forest. Il teste
également HistGradientBoosting et un stacking Random Forest + HistGradientBoosting.
Les trois derniers utilisent des anomalies artificielles pour créer les labels
nécessaires à l'apprentissage supervisé.

## Modèle de production et interface

Le script choisit le modèle supervisé ayant le meilleur F1 synthétique macro
dans le rapport du benchmark, puis le réentraîne sur tout l'historique, avec un
estimateur séparé pour chaque série OPCVM éligible. Le modèle sélectionné est
actuellement Random Forest (F1 synthétique macro 0,7734, contre 0,7731 pour le
stacking). Ces scores mesurent uniquement la détection d'anomalies artificielles.

```powershell
.\.venv\Scripts\python.exe -m ml.production
.\.venv\Scripts\python.exe -m streamlit run dashboard\app.py
```

Le modèle local est écrit dans `models/production_model.joblib` et la run de
production, avec son artefact, est également suivie dans MLflow. L'interface
présente le benchmark et ses alertes hors échantillon, puis permet de saisir une
nouvelle valeur pour une série et d'obtenir une prédiction à partir de son
historique. Cette prédiction est expérimentale : les modèles sont entraînés avec
des anomalies synthétiques et ne démontrent pas la détection d'anomalies réelles.

## Versionnement DVC

Installer les dépendances, initialiser DVC une seule fois, puis suivre les jeux
de données et le rapport déjà calculés :

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\dvc.exe init
.\.venv\Scripts\dvc.exe add data\processed\opcvm_consolide.csv
.\.venv\Scripts\dvc.exe add data\processed\opcvm_features.csv
.\.venv\Scripts\dvc.exe add data\processed\opcvm_anomalies.csv
.\.venv\Scripts\dvc.exe add reports\model_benchmark.csv
```

Le modèle de production est la sortie du pipeline DVC :

```powershell
$env:PATH = (Resolve-Path '.\.venv\Scripts').Path + ';' + $env:PATH
.\.venv\Scripts\dvc.exe repro
.\.venv\Scripts\dvc.exe status
```

DVC conserve les fichiers dans son cache local et Git suit les petits fichiers
`.dvc` et `dvc.lock`. Aucun stockage distant n'est configuré pour le moment :
les données et le modèle restent dans le cache DVC local. Pour les partager plus
tard, configure un stockage objet compatible DVC, puis utilise `dvc push` et
`dvc pull`. Ne versionne jamais de jeton ou de clé d'accès dans Git.

## Lancer le dashboard avec Docker Compose

Le build nécessite que le checkout local DVC contienne déjà le modèle et les
fichiers CSV traités. Vérifie leur présence, puis construis et démarre
l'application :

```powershell
docker compose up --build -d
docker compose ps
```

Ouvre ensuite `http://localhost:8501`. Pour suivre les logs ou arrêter
l'application :

```powershell
docker compose logs -f dashboard
docker compose down
```

L'image contient le dashboard, le modèle et les CSV nécessaires; elle n'inclut
pas les archives brutes, MLflow ni le cache DVC. Les versions des dépendances
de l'image sont fixées dans `requirements-app.txt` pour correspondre à celles
utilisées pour sérialiser le modèle. La version actuelle sert le dashboard
localement; elle ne publie pas l'application sur Internet.

Le workflow GitHub Actions valide les tests et la configuration Docker. La
publication GHCR est volontairement désactivée par défaut, car les fichiers
volumineux du modèle et des données sont suivis par DVC et aucun stockage
distant n'est configuré. Elle ne doit être activée avec la variable de dépôt
`PUBLISH_IMAGES=true` qu'après avoir configuré un stockage DVC et une étape CI
qui restaure ces artefacts.

## API FastAPI et erreurs HTTP

Docker Compose démarre l'API FastAPI sur `http://localhost:8000`. Sa
documentation interactive est disponible sur `http://localhost:8000/docs`.
Les réponses utilisent les codes HTTP standards : `200` pour une requête
réussie, `404` lorsqu'aucun modèle n'existe pour la série demandée, et `422`
lorsque le corps de la requête est invalide ou ne peut pas être traité. Le code
`420` n'est pas un code HTTP standard et n'est pas utilisé par cette API.

Les modèles sont ajustés séparément pour chaque série
catégorie/tableau/indicateur. Le découpage est chronologique : entraînement sur
les 70 % de dates les plus anciennes, test sur les 30 % les plus récentes.
Les anomalies artificielles perturbent la valeur d'origine puis recalculent
variation et scores robustes, au lieu de changer arbitrairement plusieurs
features. Leurs amplitudes sont générées avec la même règle en entraînement et
en test. Ces cas synthétiques ne prouvent toujours pas la détection d'anomalies
réelles. Les colonnes `anomalie_<modele>` et `score_<modele>` restent vides hors
échantillon.

Par défaut, les alertes sont écrites dans
`data/processed/opcvm_anomalies.csv` et les métriques par indicateur/modèle dans
`reports/model_benchmark.csv`. Le rapport inclut le taux d'alertes sur les
observations non modifiées; sans labels réels, ce taux ne doit pas être
interprété comme un taux de faux positifs réel.
