# 🎓 Analyse et Prédiction des Performances des Étudiants

Ce projet de **Data Mining** et de **Machine Learning** a pour objectif d'analyser les facteurs clés qui influencent les performances scolaires des étudiants et de concevoir un modèle prédictif capable de prévoir leur indice de performance avec précision.

L'ensemble de la démarche est implémenté et documenté sous forme de Notebook Jupyter (`Student_Performance.ipynb`).

---

## 📋 Table des Matières
1. [Description du Jeu de Données](#-description-du-jeu-de-données)
2. [Étape 1 : Exploration et Préparation des Données (EDA)](#-étape-1--exploration-et-préparation-des-données-eda)
3. [Étape 2 : Analyse de Corrélation](#-étape-2--analyse-de-corrélation)
4. [Étape 3 : Modélisation et Optimisation (GridSearchCV & CV)](#-étape-3--modélisation-et-optimisation-gridsearchcv--cv)
5. [📊 Comparaison des Performances des Modèles](#-comparaison-des-performances-des-modèles)
6. [🏆 Modèle Optimal Retenu](#-modèle-optimal-retenu)
7. [⚙️ Installation et Utilisation](#-installation-et-utilisation)

---

## 🔍 Description du Jeu de Données

Le jeu de données d'origine (`Student_Performance.csv`) contient **10 000 dossiers** d'étudiants. Chaque profil comporte plusieurs caractéristiques descriptives et une variable cible.

### Caractéristiques Prédictives :
*   **Heures étudiées (Hours Studied)** : Le nombre total d'heures passées à réviser par l'étudiant.
*   **Scores précédents (Previous Scores)** : Les scores obtenus par l'étudiant lors des examens précédents.
*   **Heures de sommeil (Sleep Hours)** : Le nombre moyen d'heures de sommeil par jour de l'étudiant.
*   **Examens blancs pratiqués (Sample Question Papers Practiced)** : Le nombre de questionnaires types ou d'examens blancs effectués par l'étudiant.
*   *Note : La colonne qualitative `Extracurricular Activities` (Activités parascolaires : Oui/Non) a été exclue lors de la préparation des données afin de simplifier l'analyse et d'optimiser l'apprentissage des modèles.*

### Variable Cible (Target) :
*   **Indice de Performance (Performance Index)** : Un indicateur continu allant de 10 à 100 représentant la performance académique globale de l'étudiant.

---

## 🧹 Étape 1 : Exploration et Préparation des Données (EDA)

1.  **Chargement & Optimisation de la Mémoire** :
    *   Le fichier CSV est importé en utilisant la bibliothèque `pandas`.
    *   Afin d'optimiser l'empreinte mémoire, les types de données ont été convertis de `int64` à `int8` pour les variables entières et de `float64` à `float32` pour la variable cible.
    *   **Résultat** : La taille mémoire du DataFrame a été réduite à seulement **78,2 Ko**, permettant des phases d'apprentissage plus rapides et fluides.
2.  **Visualisation Interactive** :
    *   Des graphiques à barres dynamiques construits avec `Plotly Express` illustrent la distribution moyenne de l'indice de performance selon les heures étudiées, les heures de sommeil, et le nombre d'examens blancs pratiqués.

---

## 📈 Étape 2 : Analyse de Corrélation

Une matrice de corrélation a été calculée sur les données numériques afin de déterminer l'intensité de la relation linéaire entre chaque caractéristique et la variable cible `Performance Index` :

| Variable | Coefficient de Corrélation avec `Performance Index` | Interprétation |
| :--- | :---: | :--- |
| **Previous Scores** (Notes antérieures) | **0.915189** (91,5 %) | Relation positive extrêmement forte (meilleur prédicteur) |
| **Hours Studied** (Heures d'étude) | **0.373730** (37,4 %) | Relation positive modérée |
| **Sleep Hours** (Heures de sommeil) | **0.048106** (4,8 %) | Relation positive très faible |
| **Sample Question Papers Practiced** (Examens blancs) | **0.043268** (4,3 %) | Relation positive très faible |

> [!NOTE]
> La note précédente d'un étudiant est le facteur prépondérant et déterminant de ses performances futures. Les heures de révisions jouent également un rôle contributif non négligeable.

---

## 🛠️ Étape 3 : Modélisation et Optimisation (GridSearchCV & CV)

Étant donné que la variable cible (`Performance Index`) est continue, la tâche de prédiction est traitée comme un problème de **Régression**.

Trois types de modèles de régression ont été entraînés et évalués en combinant une recherche sur grille (**GridSearchCV**) et une **validation croisée à 6 plis (KFold=6)** :

### 1. Régression Linéaire Polynomiale (`linear_regression`)
*   **Pipeline** : Application de `PolynomialFeatures` puis de `LinearRegression`.
*   **Hyperparamètres évalués** : Degré du polynôme = `[2, 3, 4, 5]`.
*   **Coefficient R² Moyen obtenu** :
    *   **Degré 2 : 98,845 %** (Optimal)
    *   Degré 3 : 98,843 %
    *   Degré 4 : 98,837 %
    *   Degré 5 : 98,829 %

### 2. Régression SGD (Descente de Gradient Stochastique - `sgd`)
*   **Pipeline** : Utilisation directe de `SGDRegressor` pour l'apprentissage par descente de gradient.
*   **Hyperparamètres évalués** :
    *   Fonctions de perte (loss) : `squared_error`, `huber`, `epsilon_insensitive`, `squared_epsilon_insensitive`.
    *   Pénalités (régularisation) : `l1`, `l2`, `elasticnet`.
    *   Taux d'apprentissage alpha : `[0.1, 0.01, 0.0001, 0.00001]`.
*   **Meilleure performance** : ~**91,5 %** de R² (obtenu avec Huber loss, alpha=0.01, penalty='l1').

### 3. Arbre de Décision pour la Régression (`tree`)
*   **Pipeline** : Utilisation de `DecisionTreeRegressor`.
*   **Hyperparamètres évalués** :
    *   Critères de division : `squared_error`, `friedman_mse`, `absolute_error`, `poisson`.
    *   Profondeur maximale (max_depth) : `[2, 5, 7]`.
*   **Meilleure performance** : ~**98,0 %** de R² (obtenu avec le critère poisson et max_depth=7).

---

## 📊 Comparaison des Performances des Modèles

Le tableau ci-dessous synthétise les performances moyennes des meilleurs candidats de chaque famille de modèles après validation croisée :

| Modèle | Hyperparamètres Optimaux | R² Moyen (Validation Croisée) |
| :--- | :--- | :---: |
| **Régression Linéaire Polynomiale** | `poly__degree`: 2 | **98,8 %** 🏆 |
| **Arbre de Décision (Regressor)** | `criterion`: 'poisson', `max_depth`: 7 | **98,0 %** |
| **SGD Regressor** | `loss`: 'huber', `alpha`: 0.01, `penalty`: 'l1' | **91,5 %** |

---

## 🏆 Modèle Optimal Retenu

Le modèle final sélectionné est la **Régression Linéaire Polynomiale de degré 2** avec un score **R² exceptionnel de 98,8 %**.

### Pourquoi ce modèle est le plus adapté ?
1.  **Interactions non linéaires capturées** : Bien que la relation soit principalement linéaire (pilotée par `Previous Scores`), l'ajout de variables polynomiales au degré 2 permet au modèle de capter des effets d'interaction mineurs sans introduire de sur-apprentissage (overfitting).
2.  **Stabilité de la généralisation** : Les modèles de degrés supérieurs (3, 4 et 5) affichent une légère baisse de R² lors de la validation croisée, confirmant qu'un modèle quadratique (degré 2) offre le meilleur compromis biais-variance.

---

## ⚙️ Installation et Utilisation

### Prérequis
Pour exécuter ce Notebook sur votre machine, installez Python ainsi que les dépendances nécessaires :
```bash
pip install pandas scikit-learn plotly notebook
```

### Exécution du Projet
1.  Clonez ou copiez les fichiers du projet dans votre espace de travail.
2.  Assurez-vous que le fichier de données `Student_Performance.csv` est placé dans le même répertoire que le Notebook.
3.  Démarrez le serveur Jupyter Notebook :
    ```bash
    jupyter notebook
    ```
4.  Ouvrez et exécutez le fichier [Student_Performance.ipynb](file:///c:/Users/chaym/Documents/5IIR4/2M/Data%20Mining/Nouveau%20dossier/Student_Performance.ipynb).
