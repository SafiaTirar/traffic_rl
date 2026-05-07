# 🚦 Gestion Intelligente du Trafic Urbain — Q-Learning

<div align="center">

![Python](https://img.shields.io/badge/Python-3.11-blue?style=for-the-badge&logo=python&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge&logo=opensourceinitiative&logoColor=white)
![Status](https://img.shields.io/badge/Status-Active-success?style=for-the-badge&logo=github)
![RL](https://img.shields.io/badge/RL-Q--Learning-orange?style=for-the-badge&logo=openai&logoColor=white)

# 🚦 Intelligent Urban Traffic Management using Q-Learning

### Projet IAD & SMA — Cycle Ingénieur 2025-2026

*Apprentissage par renforcement pour le contrôle adaptatif des feux de circulation urbains.*

</div>

---

# 📖 Aperçu du Projet

Ce projet implémente un **agent Q-Learning tabulaire** contrôlant intelligemment les feux de circulation d’un carrefour à **4 branches** :

- Nord (N)
- Sud (S)
- Est (E)
- Ouest (O)

L’objectif principal est d’optimiser dynamiquement la circulation en :

- ✅ Réduisant les temps d’attente
- ✅ Limitant les congestions
- ✅ Maximisant le débit de véhicules
- ✅ Adaptant les décisions en temps réel

> ⚡ **Particularité importante :**  
> L’algorithme de Reinforcement Learning est implémenté **entièrement from scratch**, sans utiliser de bibliothèque RL externe.

---

# 🧠 Concepts Utilisés

- Reinforcement Learning (RL)
- Q-Learning Tabulaire
- Markov Decision Process (MDP)
- Exploration / Exploitation
- Traffic Signal Optimization
- Adaptive Traffic Control

---

# 🗂️ Structure du Projet

```text
traffic_rl/
│
├── simulation/
│   └── intersection.py
│       # Environnement MDP du carrefour
│
├── agent/
│   └── q_learning.py
│       # Implémentation Q-Learning tabulaire
│
├── baselines/
│   └── fixed_timer.py
│       # Baselines : minuterie fixe + seuil adaptatif
│
├── saved_agents/
│   # Agents entraînés sauvegardés
│
├── figures/
│   # Graphiques et résultats générés automatiquement
│
├── train.py
│   # Entraînement de l’agent + courbes de convergence
│
├── evaluate.py
│   # Évaluation comparative + export CSV
│
├── experiment_params.py
│   # Études paramétriques (α, ε)
│
├── demo.py
│   # Démonstration terminal temps réel
│
├── visual_demo.py
│   # Démonstration graphique interactive
│
└── requirements.txt
    # Dépendances Python
```

---

# 🚀 Installation

## 📋 Prérequis

- Python 3.11 recommandé
- Conda ou environnement virtuel Python
- pip

---

## 🔧 Création de l’Environnement (Conda)

```bash
conda create -n traffic_rl_env python=3.11 -y
conda activate traffic_rl_env
```

---

## 📦 Installation des Dépendances

```bash
pip install -r requirements.txt
```

---

# 🎲 Reproductibilité

Tous les scripts utilisent une seed fixe afin de garantir des résultats reproductibles.

```python
import random
import numpy as np

random.seed(42)
np.random.seed(42)
```

---

# 🎮 Commandes d’Exécution

Depuis la racine du projet :

```bash
# 1️⃣ Nettoyer les anciens résultats
rm -rf figures/*
rm -rf saved_agents/*

# 2️⃣ Entraîner les agents
python train.py

# 3️⃣ Évaluer Q-Learning vs Baselines
python evaluate.py

# 4️⃣ Étudier l'influence des hyperparamètres
python experiment_params.py

# 5️⃣ Lancer la démonstration terminal
python demo.py

# 6️⃣ Lancer la démonstration graphique
python visual_demo.py
```

---

# ⚙️ Options Avancées

## 🖥️ Démonstration Terminal

### Scénario équilibré

```bash
python demo.py --scenario balanced --steps 40 --delay 0.25
```

### Scénario asymétrique

```bash
python demo.py --scenario asymmetric --steps 60 --delay 0.15
```

---

## 🎨 Démonstration Graphique

### Animation équilibrée

```bash
python visual_demo.py --scenario balanced --steps 100 --interval 600
```

### Animation asymétrique

```bash
python visual_demo.py --scenario asymmetric --steps 100 --interval 600
```

---

## 🍎 macOS — Correction Backend Matplotlib

Si la fenêtre graphique ne s’ouvre pas sur macOS :

```bash
MPLBACKEND=MacOSX python visual_demo.py
```

---

# 📜 Description des Scripts

| 📄 Script | 🎯 Rôle |
|---|---|
| `train.py` | Entraîne l’agent Q-Learning |
| `evaluate.py` | Compare Q-Learning avec les baselines |
| `experiment_params.py` | Analyse des hyperparamètres |
| `demo.py` | Démonstration terminal interactive |
| `visual_demo.py` | Animation graphique temps réel |
| `simulation/intersection.py` | Simulation MDP du carrefour |
| `agent/q_learning.py` | Implémentation du Q-Learning |
| `baselines/fixed_timer.py` | Stratégies baselines |

---

# 🎛️ Hyperparamètres Principaux

| 🔧 Paramètre | 💎 Valeur | 📝 Description |
|---|---|---|
| `alpha (α)` | `0.1` | Taux d’apprentissage |
| `gamma (γ)` | `0.95` | Facteur d’actualisation |
| `epsilon_initial` | `1.0` | Exploration initiale |
| `epsilon_min` | `0.01` | Exploration minimale |
| `epsilon_decay` | `0.995` | Décroissance d’exploration |
| `N_LEVELS` | `5` | Niveaux de discrétisation |
| `FLOW_RATE` | `2` | Véhicules passant par étape |
| `EPISODE_LEN` | `200` | Longueur d’un épisode |
| `N_TRAIN_EPISODES` | `2000` | Nombre d’épisodes d’entraînement |

---

# 📊 Discrétisation des Files d’Attente

Afin de limiter l’explosion combinatoire de l’espace d’états, les files sont discrétisées en **5 niveaux**.

| 📏 Niveau | 🚗 Nombre de véhicules |
|---|---|
| 0 | 0 |
| 1 | 1–2 |
| 2 | 3–4 |
| 3 | 5–6 |
| 4 | 7+ |

> 💡 Toutes les files supérieures à 7 véhicules sont regroupées dans le niveau 4.

### ✅ Avantages

- Réduction de la complexité mémoire
- Apprentissage plus rapide
- Q-table plus compacte
- Bonne représentation du trafic

---

# 🚗 Scénarios de Trafic

| 🌍 Scénario | 📝 Description |
|---|---|
| `balanced` | Trafic équilibré sur les 4 axes |
| `asymmetric` | Trafic asymétrique avec charges variables |

---

# 📈 Métriques d’Évaluation

Le script `evaluate.py` génère plusieurs métriques de performance.

| 📊 Métrique | 📝 Description |
|---|---|
| `average_reward` | Récompense moyenne |
| `average_queue_length` | Longueur moyenne des files |
| `total_waiting_time` | Temps d’attente cumulé |
| `throughput` | Véhicules passés par étape |
| `max_queue_length` | File maximale observée |
| `saturation_rate` | Taux de saturation |
| `phase_changes` | Nombre de changements de phase |
| `improvement_vs_fixed_pct` | Gain par rapport au timer fixe |

---

# 📁 Sorties Générées

## 📊 Figures et Graphiques (`figures/`)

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

---

## 💾 Agents Sauvegardés (`saved_agents/`)

```text
agent_balanced.pkl
agent_asymmetric.pkl
```

---

# ✅ Contraintes Techniques Respectées

- ✅ Python 3.x natif
- ✅ Q-Learning implémenté from scratch
- ✅ Aucune bibliothèque RL externe
- ✅ Architecture modulaire
- ✅ Séparation simulation / agent
- ✅ Scripts distincts entraînement / évaluation
- ✅ Génération automatique des résultats
- ✅ Démonstration temps réel
- ✅ Comparaison avec baselines
- ✅ Reproductibilité complète

---

# 🎬 Démonstrations

## 🖥️ Mode Terminal (`demo.py`)

Affichage temps réel :

- 📍 État courant
- 🚗 Files N/S/E/O
- 🤖 Action choisie
- ⭐ Récompense
- 🔄 Throughput
- ✅ Véhicules passés

---

## 🎨 Mode Graphique (`visual_demo.py`)

Animation interactive avec Matplotlib :

- 📈 Évolution des files
- 🚦 Feu actif
- 🧠 Décisions de l’agent
- 📊 Métriques temps réel

---

# 📚 Bibliothèques Utilisées

| 📦 Bibliothèque | 🎯 Utilisation |
|---|---|
| NumPy | Calcul numérique |
| Pandas | Analyse et export CSV |
| Matplotlib | Visualisations et animations |
| Seaborn | Graphiques statistiques |
| Pickle | Sauvegarde des agents |
| Collections | Structures optimisées |

---

# 👥 Auteurs

<div align="center">

| 👨‍💻 Auteur | 🎓 Rôle |
|---|---|
| MADHOUR Souhaib | Développement & Implémentation |
| TIRAR Safia | Développement & Implémentation |

### Encadré par

**M. QAFFOU Issam**

### 🏫 Année Universitaire

**2025 – 2026**

</div>

---

# 📄 Licence

<div align="center">

![MIT License](https://img.shields.io/badge/License-MIT-yellow.svg)

</div>

Ce projet est distribué sous licence **MIT**.

Voir le fichier `LICENSE` pour plus d’informations.

---

## 📝 MIT License

```text
MIT License

Copyright (c) 2026
MADHOUR Souhaib & TIRAR Safia

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

<div align="center">

# ⭐ Intelligent Traffic Optimization with Reinforcement Learning

### Built with Python • Q-Learning • Matplotlib • NumPy

</div>