class FixedTimerBaseline:
    def __init__(self, cycle_length=10):
        self.cycle_length = cycle_length
        self.counter = 0

    def reset(self):
        self.counter = 0

    def choose_action(self, state):
        phase = state[-1]

        # Si on est en orange → terminer le changement
        if phase == 2:
            return 1

        self.counter += 1

        if self.counter >= self.cycle_length:
            self.counter = 0
            return 1

        return 0


class AdaptiveThresholdBaseline:
    """
    Baseline adaptative simple :
    change de phase si l’axe opposé devient beaucoup plus chargé.
    """

    def __init__(self, threshold=3, min_green=5):
        self.threshold = threshold
        self.min_green = min_green
        self.green_counter = 0

    def reset(self):
        self.green_counter = 0

    def choose_action(self, state):

        q_n, q_s, q_e, q_w, phase = state

        # orange → terminer transition
        if phase == 2:
            return 1

        self.green_counter += 1

        # respecter un minimum de temps vert
        if self.green_counter < self.min_green:
            return 0

        ns_load = q_n + q_s
        ew_load = q_e + q_w

        # NS vert
        if phase == 0:

            if ew_load - ns_load >= self.threshold:
                self.green_counter = 0
                return 1

        # EW vert
        elif phase == 1:

            if ns_load - ew_load >= self.threshold:
                self.green_counter = 0
                return 1

        return 0