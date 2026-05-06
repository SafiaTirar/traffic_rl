# experiment_params.py

import os
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from train import train_agent
from evaluate import evaluate_policy


SCENARIOS = ['balanced', 'asymmetric']
ALPHAS = [0.1, 0.3, 0.5]
EPSILONS = [0.1, 0.2, 0.5]
N_TRAIN_EPISODES = 500 
N_EVAL_EPISODES = 10


def run_experiments(save_dir='figures'):
    os.makedirs(save_dir, exist_ok=True)
    rows = []

    for scenario in SCENARIOS:
        print('\n' + '═' * 70)
        print(f' EXPÉRIMENTATION PARAMÈTRES — {scenario}')
        print('═' * 70)

        for alpha in ALPHAS:
            for epsilon in EPSILONS:
                params = {
                    'alpha': alpha,
                    'gamma': 0.95,
                    'epsilon': epsilon,
                    'epsilon_min': 0.01,
                    'epsilon_decay': 0.995,
                    'n_episodes': N_TRAIN_EPISODES,
                }
                print(f'  Entraînement: alpha={alpha}, epsilon={epsilon}')
                agent, history = train_agent(scenario, params=params, verbose=False)
                agent.epsilon = 0.0

                lambdas = history['scenario']['lambdas']
                eval_res = evaluate_policy(agent, lambdas, n_episodes=N_EVAL_EPISODES, seed_start=1000)

                row = {
                    'scenario': scenario,
                    'alpha': alpha,
                    'epsilon_initial': epsilon,
                    'final_training_reward_mean_last_100': float(np.mean(history['rewards'][-100:])),
                    'final_training_waiting_mean_last_100': float(np.mean(history['avg_waiting'][-100:])),
                    'evaluation_average_reward': float(np.mean(eval_res['rewards'])),
                    'evaluation_average_queue_length': float(np.mean(eval_res['average_queue_length'])),
                    'evaluation_throughput': float(np.mean(eval_res['throughput'])),
                    'visited_states': len(agent.Q),
                }
                rows.append(row)
                print(f"    → eval reward={row['evaluation_average_reward']:.1f}, "
                      f"queue={row['evaluation_average_queue_length']:.2f}, "
                      f"throughput={row['evaluation_throughput']:.2f}")

    csv_path = os.path.join(save_dir, 'param_experiments.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f'\n  → CSV sauvegardé : {csv_path}')

    plot_param_results(rows, save_dir)
    return rows


def plot_param_results(rows, save_dir='figures'):
    os.makedirs(save_dir, exist_ok=True)

    for scenario in SCENARIOS:
        scenario_rows = [r for r in rows if r['scenario'] == scenario]
        fig, ax = plt.subplots(figsize=(10, 6))

        for alpha in ALPHAS:
            subset = [r for r in scenario_rows if r['alpha'] == alpha]
            subset = sorted(subset, key=lambda r: r['epsilon_initial'])
            xs = [r['epsilon_initial'] for r in subset]
            ys = [r['evaluation_average_reward'] for r in subset]
            ax.plot(xs, ys, marker='o', linewidth=2, label=f'alpha={alpha}')

        ax.set_title(f'Influence de alpha et epsilon — {scenario}')
        ax.set_xlabel('epsilon initial')
        ax.set_ylabel('récompense moyenne en évaluation')
        ax.grid(True, alpha=0.3)
        ax.legend()

        path = os.path.join(save_dir, f'param_experiments_{scenario}.png')
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f'  → Figure sauvegardée : {path}')


def main():
    run_experiments()
    print('\n✓ Expérimentation terminée. Résultats dans figures/.')


if __name__ == '__main__':
    main()
