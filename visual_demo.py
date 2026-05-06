# visual_demo.py

import matplotlib
matplotlib.use("MacOSX")  # Important : avant matplotlib.pyplot

import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from simulation.intersection import Intersection
from agent.q_learning import QLearningAgent


SCENARIOS = {
    "balanced": {
        "lambdas": (0.5, 0.5, 0.5, 0.5),
        "agent_path": "saved_agents/agent_balanced.pkl",
        "description": "Trafic équilibré",
    },
    "asymmetric": {
        "lambdas": (1.2, 1.0, 0.2, 0.2),
        "agent_path": "saved_agents/agent_asymmetric.pkl",
        "description": "Trafic asymétrique",
    },
}

PHASE_LABELS = {
    0: "N/S vert",
    1: "E/O vert",
    2: "Orange",
}

ACTION_LABELS = {
    0: "MAINTENIR",
    1: "CHANGER",
}


def load_agent(scenario_name):
    cfg = SCENARIOS[scenario_name]
    agent = QLearningAgent()

    if not os.path.exists(cfg["agent_path"]):
        raise FileNotFoundError(
            f"Agent introuvable : {cfg['agent_path']}. "
            "Lance d’abord : python train.py"
        )

    agent.load(cfg["agent_path"])
    agent.epsilon = 0.0

    print(f"[Agent] Chargé depuis {cfg['agent_path']}")
    return agent


def run_visual_demo(scenario_name="balanced", steps=100, interval=600, seed=123):
    np.random.seed(seed)

    cfg = SCENARIOS[scenario_name]
    env = Intersection(lambdas=cfg["lambdas"])
    agent = load_agent(scenario_name)

    state = env.reset()

    history = {
        "state": state,
        "step": 0,
        "total_reward": 0.0,
        "last_reward": 0.0,
        "last_action": 0,
        "last_info": {
            "queues": env.queues.copy(),
            "phase": env.phase,
            "vehicles_passed": 0,
        },
    }

    fig, ax = plt.subplots(figsize=(9, 6))

    directions = ["Nord", "Sud", "Est", "Ouest"]
    x = np.arange(len(directions))

    bars = ax.bar(x, [0, 0, 0, 0])

    ax.set_xticks(x)
    ax.set_xticklabels(directions)
    ax.set_ylim(0, env.MAX_QUEUE + 2)
    ax.set_ylabel("Nombre de véhicules en attente")
    ax.set_title(f"Démo visuelle Q-Learning — {cfg['description']}")

    info_text = ax.text(
        0.02,
        0.95,
        "",
        transform=ax.transAxes,
        fontsize=11,
        verticalalignment="top",
        bbox=dict(boxstyle="round", alpha=0.15),
    )

    def update(frame):
        if history["step"] < steps:
            action = agent.choose_action(history["state"], greedy=True)
            next_state, reward, done, info = env.step(action)

            history["state"] = next_state
            history["step"] += 1
            history["total_reward"] += reward
            history["last_reward"] = reward
            history["last_action"] = action
            history["last_info"] = info

        info = history["last_info"]
        queues = info["queues"]

        for bar, value in zip(bars, queues):
            bar.set_height(value)

        phase = info["phase"]

        if phase == 0:
            active = "N/S"
        elif phase == 1:
            active = "E/O"
        else:
            active = "Aucun axe"

        metrics = env.get_metrics()

        info_text.set_text(
            f"Step : {history['step']}/{steps}\n"
            f"Phase actuelle : {PHASE_LABELS.get(phase, 'Inconnue')}\n"
            f"Axe autorisé : {active}\n"
            f"Action agent : {ACTION_LABELS.get(history['last_action'], 'Inconnue')}\n"
            f"Reward instantanée : {history['last_reward']:.2f}\n"
            f"Reward cumulée : {history['total_reward']:.2f}\n"
            f"Véhicules passés step : {info.get('vehicles_passed', 0)}\n"
            f"Throughput moyen : {metrics.get('throughput', 0):.2f}\n"
            f"File moyenne : {metrics.get('average_queue_length', 0):.2f}"
        )

        ax.set_title(
            f"Démo visuelle Q-Learning — {cfg['description']} | "
            f"λ={cfg['lambdas']}"
        )

        return list(bars) + [info_text]

    global anim
    anim = FuncAnimation(
        fig,
        update,
        frames=steps,
        interval=interval,
        blit=False,
        repeat=False,
    )

    plt.tight_layout()
    print(f"[Matplotlib backend] {matplotlib.get_backend()}")
    plt.show()


def main():
    parser = argparse.ArgumentParser(
        description="Visualisation live du contrôle de trafic par Q-Learning."
    )

    parser.add_argument(
        "--scenario",
        choices=list(SCENARIOS.keys()),
        default="balanced",
        help="Scénario de trafic à visualiser.",
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=100,
        help="Nombre de pas de simulation.",
    )

    parser.add_argument(
        "--interval",
        type=int,
        default=600,
        help="Temps entre deux frames en millisecondes.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=123,
        help="Graine aléatoire pour rendre la démo reproductible.",
    )

    args = parser.parse_args()

    run_visual_demo(
        scenario_name=args.scenario,
        steps=args.steps,
        interval=args.interval,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()