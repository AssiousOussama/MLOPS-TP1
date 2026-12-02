# MLOps — Prédiction de l'attrition client (Customer Churn)

## Présentation du projet

Ce projet fil rouge a pour objectif de mettre en place progressivement une chaîne MLOps complète autour d'un problème de prédiction de l'attrition client.

L'attrition client (ou *customer churn*) correspond au fait qu'un client cesse d'utiliser les services d'une entreprise. L'objectif du modèle est d'estimer le risque qu'un client quitte l'entreprise à partir des données disponibles.

Au-delà de l'entraînement d'un modèle de machine learning, ce projet permet de mettre en pratique différentes étapes du cycle de vie d'un modèle : versioning des données et du code, suivi des expériences, gestion des modèles, déploiement d'une API et surveillance de l'évolution des données.

**Auteur :** Iliass ERAHOUTEN

## Objectifs pédagogiques

- Versionner le code source et les configurations avec Git.
- Gérer plusieurs versions du jeu de données avec DVC.
- Rendre les entraînements reproductibles grâce à un fichier de configuration.
- Enregistrer les hyperparamètres, les métriques et les artefacts avec MLflow.
- Comparer plusieurs modèles de classification.
- Enregistrer un modèle dans le MLflow Model Registry.
- Préparer le déploiement et le monitoring du modèle dans la suite du projet.

## Avancement du projet

Le projet évolue par étapes dans le même dépôt. Chaque étape terminée est identifiée par un tag Git.

| Étape | Contenu | Tag Git | Statut |
|---|---|---|---|
| TP 1 | Git, DVC, MLflow Tracking et Model Registry | `tp1-done` | Terminé |
| TP 2 | API FastAPI, Docker et détection de drift | `tp2-done` (prévu) | À venir |

## Technologies utilisées

| Technologie | Rôle dans le projet |
|---|---|
| Python | Génération des données et entraînement des modèles |
| pandas | Manipulation des données |
| scikit-learn | Prétraitement, classification et évaluation |
| Git | Versioning du code et des fichiers de configuration |
| DVC | Versioning et gestion des données |
| MLflow Tracking | Suivi et comparaison des expériences |
| MLflow Model Registry | Gestion des versions du modèle |
| FastAPI | Déploiement d'une API de prédiction (prévu au TP 2) |
| Docker | Conteneurisation de l'application (prévue au TP 2) |

## Architecture du pipeline MLOps

Le pipeline actuel couvre la génération et le versioning des données, leur utilisation pour l'entraînement, l'évaluation des modèles et l'enregistrement du modèle retenu.

```mermaid
flowchart TD
    A["Génération des données"] --> B["Dataset churn.csv"]
    B --> C["Versioning DVC"]
    C --> D["Prétraitement des données"]
    P["Configuration params.yaml"] --> D
    D --> E["Entraînement du modèle"]
    E --> F["Évaluation sur les données de test"]
    E --> G["MLflow Tracking"]
    F --> G
    G --> H["Comparaison des expériences"]
    H --> I["MLflow Model Registry"]
    I -. "TP 2 : à venir" .-> J["API FastAPI / Docker"]
    J -.-> K["Monitoring et détection de drift"]
```

Git permet de versionner le code, la configuration et les fichiers pointeurs DVC. MLflow conserve les informations relatives aux entraînements et aux modèles.

## Structure du dépôt

```text
.
├── .dvc/                     # Configuration de DVC
├── data/
│   └── raw/
│       └── churn.csv.dvc     # Fichier de suivi DVC du dataset
├── docs/                     # Rapport de TP et documentation
│   └── captures/             # Captures d'écran des résultats
├── src/
│   ├── generate_data.py      # Génération des datasets v1, v2 et drifted
│   └── train.py              # Prétraitement, entraînement et suivi MLflow
├── params.yaml               # Paramètres des données et du modèle
├── requirements.txt          # Dépendances Python
└── README.md                 # Présentation et utilisation du projet
```

Le fichier `churn.csv` n'est pas directement versionné dans Git. DVC crée un fichier pointeur `churn.csv.dvc` qui permet d'identifier la version des données.

## Installation et reproduction du TP 1

### 1. Prérequis

- Git.
- Python 3.10 à 3.12.
- Un terminal PowerShell sous Windows ou un terminal sous Linux/macOS.

Les versions de bibliothèques fixées dans `requirements.txt` ne sont pas compatibles avec Python 3.14. Python 3.12 est la version utilisée pour réaliser le TP.

Une fois le dépôt récupéré, exécuter les commandes suivantes depuis sa racine.

### 2. Créer l'environnement virtuel

Sous Windows (PowerShell) :

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Sous Linux ou macOS :

```bash
python --version
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Vérifier ensuite l'installation :

```bash
git --version
dvc --version
mlflow --version
```

### 3. Générer les données

Les données du projet sont synthétiques. Le script de génération permet de créer plusieurs versions du jeu de données.

Pour reproduire les expériences du TP 1, générer la version v2 :

```bash
python src/generate_data.py v2
```

Cette version contient 1500 clients. La version v1 contient 1000 clients :

```bash
python src/generate_data.py v1
```

Avant de lancer les entraînements présentés ci-dessous, vérifier que les données et le paramètre de version correspondent bien à v2.

### 4. Configurer et entraîner un modèle

Le fichier `params.yaml` centralise les paramètres utilisés pendant l'entraînement, notamment :

- le chemin et la version du jeu de données ;
- la proportion des données réservée au test ;
- les paramètres de reproductibilité ;
- le type de modèle et ses hyperparamètres.

Deux types de modèles sont utilisés : la régression logistique et le Random Forest.

Le prétraitement des données repose sur un pipeline scikit-learn, avec une standardisation des variables numériques (`StandardScaler`) et un encodage des variables catégorielles (`OneHotEncoder`).

Pour lancer un entraînement :

```bash
python src/train.py
```

Pour réaliser une nouvelle expérience, modifier les paramètres du modèle dans `params.yaml`, puis relancer la commande.

### 5. Consulter les expériences dans MLflow

Démarrer l'interface MLflow depuis la racine du projet :

```bash
mlflow ui --port 5001
```

L'interface est accessible à l'adresse :

[http://localhost:5001](http://localhost:5001)

Pour chaque entraînement, MLflow permet de consulter les hyperparamètres, les métriques, la matrice de confusion et le modèle entraîné. Plusieurs runs peuvent également être comparés directement dans l'interface.

## Versioning des données avec DVC

Deux versions des données sont associées à des tags Git :

| Tag Git | Version | Nombre de clients |
|---|---|---:|
| `data-v1` | v1 | 1000 |
| `data-v2` | v2 | 1500 |

Pour consulter les tags :

```bash
git tag
```

Lorsque les données correspondantes sont présentes dans le cache DVC, il est possible de retrouver la première version :

```bash
git checkout data-v1
dvc checkout
```

Pour retrouver la deuxième version :

```bash
git checkout data-v2
dvc checkout
```

Pour revenir à la branche principale :

```bash
git checkout main
dvc checkout
```

Ces manipulations doivent être réalisées après avoir enregistré les éventuelles modifications locales.

### Stockage DVC

Dans l'environnement utilisé pour ce TP, le stockage distant DVC est simulé par un dossier local sous Windows :

```text
C:\Temp\dvc-remote-storage
```

Ce stockage n'est pas partagé entre les machines. Sur un nouveau poste ne disposant ni du cache ni de ce stockage, les commandes `dvc pull` et `dvc checkout` ne permettent pas de récupérer les données manquantes.

Il est alors possible de régénérer le jeu de données avec le script fourni :

```bash
python src/generate_data.py v2
```

Cette solution permet de reproduire les expériences sans accéder au stockage DVC d'origine.

## Résultats du TP 1

Trois entraînements ont été réalisés sur le jeu de données v2, composé de 1500 clients. Une proportion de 20 % des données, soit 300 clients, a été utilisée pour l'évaluation.

| Run | Modèle | Accuracy | F1-score | ROC-AUC |
|---:|---|---:|---:|---:|
| 1 | Random Forest (100 arbres, profondeur 6) | 0,6933 | 0,7401 | **0,7673** |
| 2 | Régression logistique (C = 0,5) | **0,7000** | **0,7443** | 0,7637 |
| 3 | Random Forest (250 arbres, profondeur 10) | 0,6867 | 0,7374 | 0,7472 |

Les meilleurs résultats pour chaque métrique sont indiqués en gras.

### Interprétation des résultats

La régression logistique obtient la meilleure accuracy (70 %) et le meilleur F1-score (0,7443). Le premier Random Forest obtient le meilleur ROC-AUC (0,7673).

Le troisième modèle, malgré un nombre d'arbres et une profondeur plus importants, obtient des résultats légèrement inférieurs. Dans cette expérience, augmenter la complexité du modèle n'a donc pas amélioré ses performances sur les données de test.

Les écarts restent faibles et ne suffisent pas à démontrer un surapprentissage.

## Gestion des modèles avec MLflow Model Registry

Le modèle retenu a été enregistré dans le registre MLflow sous les informations suivantes :

| Propriété | Valeur |
|---|---|
| Nom du modèle | `churn-predictor` |
| Version | 1 |
| Alias | `production` |

Référence du modèle :

```text
models:/churn-predictor@production
```

L'utilisation d'un alias permet à une application de faire référence au modèle retenu sans devoir modifier son code à chaque changement de version.

Le registre et les artefacts correspondants doivent rester accessibles pour pouvoir charger ce modèle dans la suite du projet.

## Documentation et reproductibilité

Le dossier [docs/](docs/) contient le rapport LaTeX du TP et les captures d'écran des différentes étapes.

Les captures servent notamment à documenter :

- l'initialisation de Git et DVC ;
- le changement de version des données ;
- les entraînements et les comparaisons dans MLflow ;
- l'enregistrement du modèle dans le Model Registry ;
- la validation finale du dépôt.

Le dossier `mlruns/`, qui contient les expériences MLflow locales, est ignoré par Git. Après un clone, il faut donc relancer les entraînements pour recréer localement les traces des expériences. Le modèle enregistré dans le registre d'origine n'est pas automatiquement récupéré avec le code source.

L'état du projet à la fin du TP 1 est identifié par le tag `tp1-done`.

## Prochaines étapes — TP 2

La suite du projet portera sur le déploiement et la surveillance du modèle :

- créer une API de prédiction avec FastAPI ;
- charger un modèle enregistré dans MLflow ;
- conteneuriser l'application avec Docker ;
- tester les prédictions de l'API ;
- utiliser les données simulant un changement de distribution ;
- mettre en place une détection de drift pour identifier l'évolution des données.

Ces fonctionnalités sont prévues pour le TP 2 et ne font pas encore partie du pipeline validé au TP 1.

## Conclusion

Le TP 1 a permis de mettre en place les bases d'un projet MLOps reproductible. Git et DVC facilitent le suivi du code et des données, tandis que MLflow permet de comparer les expériences et de gérer les modèles. La prochaine étape consiste à exploiter le modèle dans une application et à surveiller son comportement au cours du temps.
