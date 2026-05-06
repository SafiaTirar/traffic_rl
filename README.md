````markdown
# Gestion intelligente du trafic urbain — Q-Learning

Projet IAD & SMA — Cycle Ingénieur 2025-2026.

Ce projet implémente un agent Q-Learning tabulaire contrôlant les feux d’un carrefour à 4 branches : Nord, Sud, Est et Ouest.

L’algorithme Q-Learning est implémenté manuellement from scratch, sans bibliothèque RL externe. Les bibliothèques utilisées servent uniquement au calcul numérique, à la visualisation et à l’export des résultats.

---

# Structure

```text
traffic_rl/
├── simulation/intersection.py   # Environnement MDP du carrefour
├── agent/q_learning.py          # Agent Q-Learning tabulaire
├── baselines/fixed_timer.py     # Baselines : minuterie fixe + seuil adaptatif
├── train.py                     # Entraînement + courbes de convergence
├── evaluate.py                  # Évaluation comparative + export CSV
├── experiment_params.py         # Expériences alpha / epsilon
├── demo.py                      # Démonstration live terminal
├── visual_demo.py               # Démonstration graphique live Matplotlib
├── requirements.txt             # Dépendances Python
├── saved_agents/                # Agents sauvegardés
└── figures/                     # Figures et CSV générés automatiquement
````

---

# Installation

Python recommandé : **Python 3.11**

Il est recommandé d’utiliser un environnement dédié.

## Création environnement Conda

```bash
conda create -n traffic_rl_env python=3.11 -y
conda activate traffic_rl_env
```

## Installation des dépendances

```bash
pip install -r requirements.txt
```

---

# Reproductibilité

Le projet utilise une seed fixe (`SEED = 42`) dans les scripts d’entraînement afin d’assurer une meilleure reproductibilité des expériences et des résultats.

---

# Commandes d’exécution

Depuis la racine du projet :

```bash
# 1. Supprimer anciens résultats (optionnel mais recommandé)
rm -rf figures/*
rm -rf saved_agents/*

# 2. Entraîner les agents
python train.py

# 3. Évaluer Q-Learning vs baselines
python evaluate.py

# 4. Tester l’influence de alpha et epsilon
python experiment_params.py

# 5. Lancer une démonstration live terminal
python demo.py

# 6. Lancer une visualisation graphique live
python visual_demo.py
```

---

# Options utiles

## Démo terminal

```bash
python demo.py --scenario balanced --steps 40 --delay 0.25

python demo.py --scenario asymmetric --steps 60 --delay 0.15
```

## Démo graphique

```bash
python visual_demo.py --scenario balanced --steps 100 --interval 600

python visual_demo.py --scenario asymmetric --steps 100 --interval 600
```

## macOS — correction backend Matplotlib

Si la fenêtre graphique ne s’ouvre pas sur macOS :

```bash
MPLBACKEND=MacOSX python visual_demo.py
```

---

# Rôle des scripts

| Script                       | Rôle                                                                                    |
| ---------------------------- | --------------------------------------------------------------------------------------- |
| `train.py`                   | Entraîne l’agent Q-Learning, sauvegarde les agents et génère les courbes de convergence |
| `evaluate.py`                | Compare Q-Learning avec les baselines sur plusieurs scénarios                           |
| `experiment_params.py`       | Analyse l’influence de α et ε sur les performances                                      |
| `demo.py`                    | Démonstration textuelle live étape par étape                                            |
| `visual_demo.py`             | Animation graphique temps réel avec Matplotlib                                          |
| `simulation/intersection.py` | Simulation MDP du carrefour                                                             |
| `agent/q_learning.py`        | Implémentation Q-Learning from scratch                                                  |
| `baselines/fixed_timer.py`   | Baselines de référence                                                                  |

---

# Paramètres principaux

| Paramètre          | Valeur par défaut | Rôle                             |
| ------------------ | ----------------: | -------------------------------- |
| `alpha`            |               0.1 | Taux d’apprentissage             |
| `gamma`            |              0.95 | Facteur d’actualisation          |
| `epsilon initial`  |               1.0 | Exploration initiale             |
| `epsilon_min`      |              0.01 | Exploration minimale             |
| `epsilon_decay`    |             0.995 | Décroissance exploration         |
| `N_LEVELS`         |                 5 | Niveaux de discrétisation        |
| `FLOW_RATE`        |                 2 | Véhicules pouvant passer par pas |
| `EPISODE_LEN`      |               200 | Durée d’un épisode               |
| `N_TRAIN_EPISODES` |              2000 | Nombre d’épisodes d’entraînement |

---

# Discrétisation des files

Les files d’attente sont discrétisées en 5 niveaux afin de limiter la taille de l’espace d’états et permettre l’utilisation d’un Q-Learning tabulaire.

Les files supérieures à 7 véhicules sont regroupées dans le même niveau discret afin d’éviter une explosion combinatoire de la table Q.

Cette approche constitue un compromis entre :

* précision de représentation
* complexité mémoire
* vitesse d’apprentissage

---

# Scénarios de trafic

Deux scénarios principaux sont utilisés :

| Scénario     | Description                              |
| ------------ | ---------------------------------------- |
| `balanced`   | Trafic équilibré sur les quatre branches |
| `asymmetric` | Charge plus importante sur certains axes |

---

# Métriques d’évaluation

`evaluate.py` exporte les métriques suivantes :

| Métrique                   | Description                    |
| -------------------------- | ------------------------------ |
| `average_reward`           | Récompense moyenne             |
| `average_queue_length`     | Longueur moyenne des files     |
| `total_waiting_time`       | Attente cumulée                |
| `throughput`               | Véhicules passés par pas       |
| `max_queue_length`         | File maximale observée         |
| `saturation_rate`          | Taux de saturation             |
| `phase_changes`            | Nombre de changements de phase |
| `improvement_vs_fixed_pct` | Gain vs baseline fixe          |

---

# Sorties générées

Les résultats sont sauvegardés automatiquement dans `figures/` :

```text
convergence_balanced.png
convergence_asymmetric.png
comparison_balanced.png
comparison_asymmetric.png
queue_evolution_balanced.png
queue_evolution_asymmetric.png
q_table_balanced.png
q_table_asymmetric.png
sensitivity_balanced.png
sensitivity_asymmetric.png
param_experiments_balanced.png
param_experiments_asymmetric.png
evaluation_results.csv
param_experiments.csv
```

Les agents entraînés sont sauvegardés dans :

```text
saved_agents/agent_balanced.pkl
saved_agents/agent_asymmetric.pkl
```

---

# Contraintes techniques respectées

Le projet respecte les contraintes de l’énoncé :

* Python 3.x
* Q-Learning implémenté from scratch
* Pas de bibliothèque RL externe
* Simulation séparée de l’agent
* Scripts distincts entraînement / évaluation
* Export des courbes et résultats
* Démonstration live temps réel
* Comparaison avec baselines

---

# Démonstration live

Le projet inclut deux modes de démonstration :

## 1. Démo terminal (`demo.py`)

Affichage live :

* état courant
* files N/S/E/O
* action agent
* reward
* throughput
* véhicules passés

## 2. Démo graphique (`visual_demo.py`)

Animation Matplotlib temps réel :

* évolution des files
* phase active
* décisions de l’agent
* métriques live

---

# Bibliothèques utilisées

* NumPy
* Pandas
* Matplotlib
* Seaborn
* Pickle
* Collections

---

# Auteurs

Réalisé par :

* MADHOUR Souhaib
* TIRAR Safia

Encadré par :

* M. QAFFOU Issam

Année universitaire :
2025 – 2026

```
```
