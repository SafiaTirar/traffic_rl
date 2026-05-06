# evaluate.py

import os
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from simulation.intersection import Intersection
from agent.q_learning import QLearningAgent
from baselines.fixed_timer import FixedTimerBaseline, AdaptiveThresholdBaseline


SCENARIOS = {
    'balanced': {
        'lambdas': (0.5, 0.5, 0.5, 0.5),
        'description': 'Trafic équilibré (λ=0.5)',
    },
    'asymmetric': {
        'lambdas': (1.2, 1.0, 0.2, 0.2),
        'description': 'Charge asymétrique (N/S dense)',
    },
}


def evaluate_policy(policy, lambdas, n_episodes=300, seed_start=42):
    """Évalue une politique sur plusieurs épisodes reproductibles."""
    rewards = []
    avg_queue_lengths = []
    total_waiting_times = []
    throughputs = []
    max_queue_lengths = []
    phase_changes = []
    saturation_rates = []

    for ep in range(n_episodes):
        np.random.seed(seed_start + ep)
        env = Intersection(lambdas=lambdas)

        if hasattr(policy, 'reset'):
            policy.reset()

        state = env.reset()
        total_reward = 0.0
        n_changes = 0
        prev_phase = state[-1]
        done = False

        while not done:
            action = policy.choose_action(state)
            next_state, reward, done, info = env.step(action)
            total_reward += reward

            if info['phase'] != prev_phase and info['phase'] != 2:
                n_changes += 1
            prev_phase = info['phase']
            state = next_state

        metrics = env.get_metrics()
        rewards.append(total_reward)
        avg_queue_lengths.append(metrics['average_queue_length'])
        total_waiting_times.append(metrics['total_waiting_time'])
        throughputs.append(metrics['throughput'])
        max_queue_lengths.append(metrics['max_queue_length'])
        saturation_rates.append(metrics['saturation_rate'])
        phase_changes.append(n_changes)

    return {
        'rewards': rewards,
        'average_queue_length': avg_queue_lengths,
        'total_waiting_time': total_waiting_times,
        'throughput': throughputs,
        'max_queue_length': max_queue_lengths,
        'saturation_rate': saturation_rates,
        'phase_changes': phase_changes,
    }


def summarize_results(results_dict, scenario_name, scenario_desc):
    """Transforme les résultats bruts en lignes tabulaires exportables."""
    rows = []
    fixed_reward = None
    if 'Fixed Timer' in results_dict:
        fixed_reward = float(np.mean(results_dict['Fixed Timer']['rewards']))

    for policy_name, res in results_dict.items():
        avg_reward = float(np.mean(res['rewards']))
        improvement_vs_fixed_pct = ''
        if fixed_reward is not None and policy_name != 'Fixed Timer':
            improvement_vs_fixed_pct = (avg_reward - fixed_reward) / abs(fixed_reward) * 100

        rows.append({
            'scenario': scenario_name,
            'scenario_description': scenario_desc,
            'policy': policy_name,
            'average_reward': avg_reward,
            'reward_std': float(np.std(res['rewards'])),
            'average_queue_length': float(np.mean(res['average_queue_length'])),
            'total_waiting_time': float(np.mean(res['total_waiting_time'])),
            'throughput': float(np.mean(res['throughput'])),
            'max_queue_length': float(np.mean(res['max_queue_length'])),
            'saturation_rate': float(np.mean(res['saturation_rate'])),
            'phase_changes': float(np.mean(res['phase_changes'])),
            'improvement_vs_fixed_pct': improvement_vs_fixed_pct,
        })
    return rows


def print_comparison_table(rows):
    print('\n' + '═' * 110)
    print('  RÉSULTATS D\'ÉVALUATION')
    print('═' * 110)
    header = (f"  {'Scénario':<12} {'Politique':<18} {'Reward moy.':>12} "
              f"{'File moy.':>10} {'Attente tot.':>13} {'Throughput':>10} "
              f"{'Max file':>9} {'Δ vs fixe':>10}")
    print(header)
    print('  ' + '─' * 108)
    for row in rows:
        delta = row['improvement_vs_fixed_pct']
        delta_txt = '' if delta == '' else f"{delta:+.1f}%"
        print(f"  {row['scenario']:<12} {row['policy']:<18} "
              f"{row['average_reward']:>12.1f} {row['average_queue_length']:>10.2f} "
              f"{row['total_waiting_time']:>13.1f} {row['throughput']:>10.2f} "
              f"{row['max_queue_length']:>9.2f} {delta_txt:>10}")
    print('═' * 110)


def export_results_csv(rows, path='figures/evaluation_results.csv'):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"  → CSV sauvegardé : {path}")


def plot_comparison(results_dict, scenario_name, scenario_desc, save_dir='figures'):
    os.makedirs(save_dir, exist_ok=True)
    names = list(results_dict.keys())

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle(f'Comparaison des politiques — {scenario_desc}', fontsize=13, fontweight='bold')

    axes[0].boxplot([results_dict[n]['rewards'] for n in names], tick_labels=names)
    axes[0].set_title('Récompense cumulée')
    axes[0].set_ylabel('Reward par épisode')
    axes[0].grid(True, alpha=0.3, axis='y')
    axes[0].tick_params(axis='x', rotation=15)

    queue_means = [np.mean(results_dict[n]['average_queue_length']) for n in names]
    queue_stds = [np.std(results_dict[n]['average_queue_length']) for n in names]
    axes[1].bar(names, queue_means, yerr=queue_stds, capsize=5)
    axes[1].set_title('Longueur moyenne des files')
    axes[1].set_ylabel('Véhicules / pas')
    axes[1].grid(True, alpha=0.3, axis='y')
    axes[1].tick_params(axis='x', rotation=15)

    throughputs = [np.mean(results_dict[n]['throughput']) for n in names]
    axes[2].bar(names, throughputs)
    axes[2].set_title('Throughput moyen')
    axes[2].set_ylabel('Véhicules passés / pas')
    axes[2].grid(True, alpha=0.3, axis='y')
    axes[2].tick_params(axis='x', rotation=15)

    plt.tight_layout()
    path = os.path.join(save_dir, f'comparison_{scenario_name}.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  → Figure sauvegardée : {path}")


def plot_queue_evolution(agent, lambdas, scenario_name, save_dir='figures'):
    os.makedirs(save_dir, exist_ok=True)
    np.random.seed(999)
    env = Intersection(lambdas=lambdas)
    state = env.reset()
    agent.epsilon = 0.0

    queues_history = []
    phases_history = []
    rewards_history = []

    done = False
    while not done:
        action = agent.choose_action(state, greedy=True)
        state, reward, done, info = env.step(action)
        queues_history.append(info['queues'].copy())
        phases_history.append(info['phase'])
        rewards_history.append(reward)

    queues_arr = np.array(queues_history)
    T = len(phases_history)

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(14, 10), sharex=True,
                                         gridspec_kw={'height_ratios': [3, 1, 1]})
    fig.suptitle(f'Évolution des files — {scenario_name}', fontsize=13, fontweight='bold')

    for i, name in enumerate(['Nord', 'Sud', 'Est', 'Ouest']):
        ax1.plot(queues_arr[:, i], label=name, linewidth=1.5)
    ax1.axhline(Intersection.MAX_QUEUE, linestyle='--', linewidth=1, label='Saturation')
    ax1.set_ylabel('Véhicules')
    ax1.set_title('Files d\'attente')
    ax1.legend(fontsize=9, ncol=5)
    ax1.grid(True, alpha=0.3)

    for t in range(T - 1):
        ax2.axvspan(t, t + 1, alpha=0.25 + 0.2 * phases_history[t] / 2)
    ax2.set_ylabel('Phase')
    ax2.set_title('Phase du feu : 0=N/S, 1=E/O, 2=orange')
    ax2.set_yticks([])

    ax3.plot(rewards_history, linewidth=1.2)
    ax3.set_ylabel('Reward')
    ax3.set_xlabel('Pas de temps')
    ax3.set_title('Récompense instantanée')
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(save_dir, f'queue_evolution_{scenario_name}.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  → Figure sauvegardée : {path}")


def main():
    os.makedirs('figures', exist_ok=True)
    all_rows = []

    for scenario_name, scenario_cfg in SCENARIOS.items():
        print(f'\n{"═" * 65}')
        print(f'  ÉVALUATION — {scenario_cfg["description"]}')
        print(f'{"═" * 65}')

        agent_path = f'saved_agents/agent_{scenario_name}.pkl'
        if not os.path.exists(agent_path):
            print(f"  ⚠ Agent non trouvé : {agent_path}")
            print("  → Lancez d'abord : python train.py")
            continue

        agent = QLearningAgent()
        agent.load(agent_path)
        agent.epsilon = 0.0

        policies = {
            'Q-Learning': agent,
            'Fixed Timer': FixedTimerBaseline(cycle_length=10),
            'Adaptive Threshold': AdaptiveThresholdBaseline(threshold=4, min_green=5),
        }

        results = {}
        for policy_name, policy in policies.items():
            print(f'  Évaluation : {policy_name} ...')
            results[policy_name] = evaluate_policy(policy, scenario_cfg['lambdas'], n_episodes=100)

        scenario_rows = summarize_results(results, scenario_name, scenario_cfg['description'])
        all_rows.extend(scenario_rows)
        plot_comparison(results, scenario_name, scenario_cfg['description'])
        plot_queue_evolution(agent, scenario_cfg['lambdas'], scenario_name)

    if all_rows:
        print_comparison_table(all_rows)
        export_results_csv(all_rows)

    print('\n✓ Évaluation terminée. Résultats dans figures/.')


if __name__ == '__main__':
    main()
