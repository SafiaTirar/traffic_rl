# demo.py

import os
import time
import argparse
import numpy as np

from simulation.intersection import Intersection
from agent.q_learning import QLearningAgent
from train import train_agent


SCENARIOS = {
    'balanced': {
        'lambdas': (0.5, 0.5, 0.5, 0.5),
        'agent_path': 'saved_agents/agent_balanced.pkl',
        'description': 'Trafic équilibré',
    },
    'asymmetric': {
        'lambdas': (1.2, 1.0, 0.2, 0.2),
        'agent_path': 'saved_agents/agent_asymmetric.pkl',
        'description': 'Trafic asymétrique',
    },
}

PHASE_LABELS = {
    0: 'N/S vert',
    1: 'E/O vert',
    2: 'Orange',
}

ACTION_LABELS = {
    0: 'MAINTENIR',
    1: 'CHANGER',
}


def load_or_train_agent(scenario_name):
    cfg = SCENARIOS[scenario_name]
    agent = QLearningAgent()

    if os.path.exists(cfg['agent_path']):
        agent.load(cfg['agent_path'])
        agent.epsilon = 0.0
        return agent

    print(f"Agent non trouvé : {cfg['agent_path']}")
    print('Entraînement rapide pour la démo...')
    params = {
        'alpha': 0.1,
        'gamma': 0.95,
        'epsilon': 1.0,
        'epsilon_min': 0.01,
        'epsilon_decay': 0.995,
        'n_episodes': 300,
    }
    agent, _ = train_agent(scenario_name, params=params, verbose=True)
    os.makedirs('saved_agents', exist_ok=True)
    agent.save(cfg['agent_path'])
    agent.epsilon = 0.0
    return agent


def run_demo(scenario_name='balanced', steps=40, delay=0.25, seed=123):
    np.random.seed(seed)
    cfg = SCENARIOS[scenario_name]
    agent = load_or_train_agent(scenario_name)
    env = Intersection(lambdas=cfg['lambdas'])
    state = env.reset()

    print('\n' + '═' * 72)
    print(f" DÉMO LIVE — {cfg['description']} | lambdas={cfg['lambdas']}")
    print(' Action 0 = maintenir | Action 1 = changer')
    print(' Phase 0 = N/S vert | Phase 1 = E/O vert | Phase 2 = orange')
    print('═' * 72)

    total_reward = 0.0
    for step in range(1, steps + 1):
        action = agent.choose_action(state, greedy=True)
        next_state, reward, done, info = env.step(action)
        total_reward += reward
        q = info['queues']

        print(f"Step {step:03d} | Phase: {PHASE_LABELS[info['phase']]:<9} "
              f"| Files: N={q[0]:>4.1f} S={q[1]:>4.1f} E={q[2]:>4.1f} W={q[3]:>4.1f} "
              f"| Action: {ACTION_LABELS[action]:<9} "
              f"| Reward: {reward:>6.1f} "
              f"| Passés: {info['vehicles_passed']:>2}")

        state = next_state
        if done:
            break
        time.sleep(delay)

    metrics = env.get_metrics()
    print('─' * 72)
    print(f"Récompense cumulée : {total_reward:.1f}")
    print(f"File moyenne       : {metrics['average_queue_length']:.2f} véhicules/pas")
    print(f"Attente totale     : {metrics['total_waiting_time']:.1f}")
    print(f"Throughput         : {metrics['throughput']:.2f} véhicules passés/pas")
    print(f"File maximale      : {metrics['max_queue_length']:.1f}")
    print('═' * 72)


def main():
    parser = argparse.ArgumentParser(description='Démonstration live du contrôle de feu par Q-Learning.')
    parser.add_argument('--scenario', choices=list(SCENARIOS.keys()), default='balanced')
    parser.add_argument('--steps', type=int, default=40)
    parser.add_argument('--delay', type=float, default=0.25)
    parser.add_argument('--seed', type=int, default=123)
    args = parser.parse_args()
    run_demo(args.scenario, args.steps, args.delay, args.seed)


if __name__ == '__main__':
    main()
