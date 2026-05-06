# simulation/intersection.py

import numpy as np


class Intersection:
    """
    Environnement MDP : carrefour à 4 branches avec feux de signalisation.

    Branches : 0=Nord, 1=Sud, 2=Est, 3=Ouest
    Phases   : 0 = N/S vert (E/O rouge)
               1 = E/O vert (N/S rouge)
               2 = orange (personne ne passe, transition)

    Espace d'états : (q_N, q_S, q_E, q_O, phase)
      - q_i ∈ {0,1,2,3,4}  (5 niveaux de discrétisation)
      - phase ∈ {0,1,2}
      → 5^4 × 3 = 1875 états distincts

    Dynamique de transition : stochastique (arrivées Poisson).
    La matrice T n'est pas connue a priori → justifie Q-Learning.
    """

    MAX_QUEUE   = 10
    N_LEVELS    = 5
    FLOW_RATE   = 2
    EPISODE_LEN = 200

    DISC_THRESHOLDS = [0, 2, 4, 7, float('inf')]

    def __init__(self, lambdas=(0.5, 0.5, 0.5, 0.5)):
        assert len(lambdas) == 4, "Il faut exactement 4 valeurs lambda"
        self.lambdas = np.array(lambdas, dtype=float)
        self.queues = np.zeros(4, dtype=float)
        self.phase = 0
        self._prev_phase = 0
        self.time = 0

        # Statistiques d'épisode utilisées par evaluate.py et demo.py
        self.total_waiting = 0.0
        self.total_arrivals = 0
        self.total_departed = 0
        self.max_queue_observed = 0.0
        self.total_saturated_steps = 0

    def reset(self):
        self.queues = np.zeros(4, dtype=float)
        self.phase = np.random.randint(0, 2)
        self._prev_phase = self.phase
        self.time = 0
        self.total_waiting = 0.0
        self.total_arrivals = 0
        self.total_departed = 0
        self.max_queue_observed = 0.0
        self.total_saturated_steps = 0
        return self._get_state()

    def step(self, action):
        """
        Action : 0 = maintenir la phase, 1 = demander un changement.
        Retourne : next_state, reward, done, info.
        """
        if action not in (0, 1):
            raise ValueError("action doit être 0 (maintenir) ou 1 (changer)")

        # 1. Appliquer l'action
        if action == 1:
            if self.phase == 2:
                self.phase = 1 - self._prev_phase
            else:
                self._prev_phase = self.phase
                self.phase = 2

        # 2. Écoulement du trafic et calcul explicite du throughput instantané
        before_flow = self.queues.copy()
        if self.phase == 0:        # N/S vert
            self.queues[0] = max(0.0, self.queues[0] - self.FLOW_RATE)
            self.queues[1] = max(0.0, self.queues[1] - self.FLOW_RATE)
        elif self.phase == 1:      # E/O vert
            self.queues[2] = max(0.0, self.queues[2] - self.FLOW_RATE)
            self.queues[3] = max(0.0, self.queues[3] - self.FLOW_RATE)

        vehicles_passed = int(np.sum(before_flow - self.queues))
        self.total_departed += vehicles_passed

        # 3. Arrivées stochastiques
        arrivals = np.random.poisson(self.lambdas)
        self.queues = np.minimum(self.queues + arrivals, self.MAX_QUEUE)
        self.total_arrivals += int(arrivals.sum())

        # 4. Récompense
        waiting = float(self.queues.sum())
        self.total_waiting += waiting
        self.max_queue_observed = max(self.max_queue_observed, float(np.max(self.queues)))

        n_saturated = int(np.sum(self.queues >= self.MAX_QUEUE))
        if n_saturated > 0:
            self.total_saturated_steps += 1
        saturation_penalty = n_saturated * 3.0
        switch_penalty = 1.0 if self.phase == 2 else 0.0
        reward = -(waiting + saturation_penalty + switch_penalty)

        # 5. Fin d'épisode
        self.time += 1
        done = self.time >= self.EPISODE_LEN

        info = {
            'queues': self.queues.copy(),
            'phase': self.phase,
            'waiting': waiting,
            'arrivals': arrivals,
            'n_saturated': n_saturated,
            'vehicles_passed': vehicles_passed,
            'total_departed': self.total_departed,
            'max_queue': float(np.max(self.queues)),
        }
        return self._get_state(), reward, done, info

    def get_metrics(self):
        return {
            'avg_waiting_per_step': self.total_waiting / max(1, self.time),
            'total_waiting_time': self.total_waiting,
            'average_queue_length': self.total_waiting / max(1, self.time),
            'total_arrivals': self.total_arrivals,
            'total_departed': self.total_departed,
            'throughput': self.total_departed / max(1, self.time),
            'max_queue_length': self.max_queue_observed,
            'saturation_rate': self.total_saturated_steps / max(1, self.time),
        }

    def get_state_space_size(self):
        return self.N_LEVELS ** 4 * 3

    def get_action_space_size(self):
        return 2

    def _discretize(self, value):
        for level, threshold in enumerate(self.DISC_THRESHOLDS):
            if value <= threshold:
                return level
        return self.N_LEVELS - 1

    def _get_state(self):
        disc = tuple(self._discretize(q) for q in self.queues)
        return disc + (self.phase,)
