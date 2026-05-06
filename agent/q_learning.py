# agent/q_learning.py

import numpy as np
import pickle
from collections import defaultdict


class QLearningAgent:
    """
    Agent Q-Learning tabulé — implémentation from scratch.

    La table Q est un defaultdict : Q[état][action] → valeur.
    On utilise un dictionnaire car l'espace est grand (1875 états)
    mais seule une fraction est visitée → économie mémoire.

    Algorithme :
        Pour chaque pas de temps t :
          1. Observer s_t
          2. Choisir a_t via ε-greedy
          3. Exécuter a_t → obtenir r_t et s_{t+1}
          4. Mettre à jour :
             Q(s_t, a_t) ← Q(s_t, a_t) + α[r_t + γ·max_a Q(s_{t+1},a) - Q(s_t,a_t)]
          5. s_t ← s_{t+1}
        Fin de l'épisode → decay ε

    Hyperparamètres clés :
        α (alpha)  : taux d'apprentissage — 0.1 est standard
        γ (gamma)  : facteur d'actualisation — 0.95 pour horizon moyen
        ε (epsilon): exploration initiale — 1.0 (tout explorer au début)
        ε_min      : plancher — 0.01 (garder 1% d'exploration en permanence)
        ε_decay    : 0.995 → ε atteint ~0.01 après ~920 épisodes
    """

    def __init__(
        self,
        n_actions     = 2,
        alpha         = 0.1,
        gamma         = 0.95,
        epsilon       = 1.0,
        epsilon_min   = 0.01,
        epsilon_decay = 0.995,
    ):
        self.n_actions     = n_actions
        self.alpha         = alpha
        self.gamma         = gamma
        self.epsilon       = epsilon
        self.epsilon_min   = epsilon_min
        self.epsilon_decay = epsilon_decay

        # Table Q : état (tuple) → array de n_actions valeurs
        # defaultdict initialise automatiquement les nouveaux états à 0
        self.Q = defaultdict(lambda: np.zeros(n_actions))

        # Historique pour analyse
        self.td_errors     = []   # erreurs TD au fil du temps
        self.updates_count = 0    # nombre total de mises à jour

    # ── Politique ────────────────────────────────────────────────────────

    def choose_action(self, state, greedy=False):
        """
        Sélectionne une action selon la politique ε-greedy.

        Si greedy=True (évaluation), retourne toujours le max Q
        sans exploration — permet de tester la politique apprise.

        Paramètres
        ----------
        state  : tuple — état courant
        greedy : bool  — si True, pure exploitation (ε=0)

        Retourne
        --------
        action : int (0 ou 1)
        """
        if not greedy and np.random.random() < self.epsilon:
            # Exploration : action aléatoire uniforme
            return np.random.randint(self.n_actions)
        else:
            # Exploitation : meilleure action selon Q
            q_vals = self.Q[state]
            # En cas d'égalité, choisir aléatoirement parmi les meilleurs
            max_q = np.max(q_vals)
            best  = np.where(q_vals == max_q)[0]
            return int(np.random.choice(best))

    # ── Apprentissage ────────────────────────────────────────────────────

    def update(self, state, action, reward, next_state, done):
        """
        Mise à jour de la valeur Q selon la règle de Bellman.

        Formule :
            Q(s,a) ← Q(s,a) + α × δ
            où δ = [R + γ·max_a' Q(s',a') − Q(s,a)]  (erreur TD)

        Si done=True : δ = R − Q(s,a)  (pas de futur)

        Paramètres
        ----------
        state      : tuple  — état courant s
        action     : int    — action effectuée a
        reward     : float  — récompense reçue R
        next_state : tuple  — état suivant s'
        done       : bool   — fin d'épisode ?
        """
        current_q = self.Q[state][action]

        if done:
            td_target = reward
        else:
            td_target = reward + self.gamma * np.max(self.Q[next_state])

        # Erreur TD (Temporal Difference error)
        td_error = td_target - current_q

        # Mise à jour in-place
        self.Q[state][action] += self.alpha * td_error

        # Mémoriser pour analyse de convergence
        self.td_errors.append(abs(td_error))
        self.updates_count += 1

    def decay_epsilon(self):
        """
        Réduit ε après chaque épisode (epsilon decay).

        ε_{t+1} = max(ε_min, ε_t × decay)

        Avec decay=0.995 et ε_0=1.0 :
          - Épisode  100 : ε ≈ 0.606
          - Épisode  500 : ε ≈ 0.082
          - Épisode  920 : ε ≈ 0.010  (plancher atteint)
        """
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    # ── Analyse ──────────────────────────────────────────────────────────

    def get_policy(self):
        """
        Retourne la politique greedy actuelle :
        dict { état → action_optimale }.
        Utile pour analyser ce que l'agent a appris.
        """
        return {state: int(np.argmax(q)) for state, q in self.Q.items()}

    def get_q_stats(self):
        """
        Statistiques résumées sur la table Q.
        Utile pour vérifier la convergence.
        """
        if not self.Q:
            return {}
        all_vals = np.concatenate(list(self.Q.values()))
        return {
            'n_states_visited' : len(self.Q),
            'q_mean'           : float(np.mean(all_vals)),
            'q_std'            : float(np.std(all_vals)),
            'q_min'            : float(np.min(all_vals)),
            'q_max'            : float(np.max(all_vals)),
            'mean_td_error'    : float(np.mean(self.td_errors[-1000:]))
                                  if self.td_errors else 0.0,
        }

    def get_recent_td_error(self, window=500):
        """Erreur TD moyenne sur les N dernières mises à jour."""
        if not self.td_errors:
            return 0.0
        return float(np.mean(self.td_errors[-window:]))

    # ── Persistance ──────────────────────────────────────────────────────

    def save(self, path):
        """Sauvegarde la table Q et l'état de l'agent."""
        data = {
            'Q'            : dict(self.Q),
            'epsilon'      : self.epsilon,
            'alpha'        : self.alpha,
            'gamma'        : self.gamma,
            'updates_count': self.updates_count,
        }
        with open(path, 'wb') as f:
            pickle.dump(data, f)
        print(f"[Agent] Sauvegardé → {path}")

    def load(self, path):
        """Charge une table Q depuis un fichier."""
        with open(path, 'rb') as f:
            data = pickle.load(f)
        self.Q             = defaultdict(
            lambda: np.zeros(self.n_actions), data['Q']
        )
        self.epsilon       = data['epsilon']
        self.alpha         = data['alpha']
        self.gamma         = data['gamma']
        self.updates_count = data.get('updates_count', 0)
        print(f"[Agent] Chargé depuis {path} | {len(self.Q)} états connus")