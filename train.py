# train.py

import os
import random
import numpy as np
import matplotlib
matplotlib.use('Agg')   # pas d'affichage graphique pendant l'entraînement
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from collections import defaultdict

from simulation.intersection import Intersection
from agent.q_learning import QLearningAgent

SEED = 42
np.random.seed(SEED)
random.seed(SEED)

# ── Configuration des scénarios ──────────────────────────────────────────

SCENARIOS = {
    'balanced': {
        'lambdas'     : (0.5, 0.5, 0.5, 0.5),
        'description' : 'Trafic équilibré (λ=0.5 partout)',
        'color'       : '#1D9E75',
    },
    'asymmetric': {
        'lambdas'     : (1.2, 1.0, 0.2, 0.2),
        'description' : 'Charge asymétrique (NS surchargé)',
        'color'       : '#534AB7',
    },
}

# ── Hyperparamètres ──────────────────────────────────────────────────────

DEFAULT_PARAMS = dict(
    alpha         = 0.1,
    gamma         = 0.95,
    epsilon       = 1.0,
    epsilon_min   = 0.01,
    epsilon_decay = 0.995,
    n_episodes    = 2000,
)


# ════════════════════════════════════════════════════════════════════════
# Fonction principale d'entraînement
# ════════════════════════════════════════════════════════════════════════

def train_agent(scenario_name, params=None, verbose=True):
    """
    Entraîne un agent Q-Learning sur un scénario donné.

    Boucle d'entraînement (point 5 de l'énoncé) :
        Pour chaque épisode :
            Réinitialiser l'environnement
            Tant que non terminé :
                1. Choisir action a via ε-greedy
                2. Exécuter step(a) → s', r, done
                3. Mettre à jour Q(s,a)
                4. s ← s'
            Décrémenter ε

    Paramètres
    ----------
    scenario_name : str    — clé dans SCENARIOS
    params        : dict   — hyperparamètres (défaut si None)
    verbose       : bool   — afficher la progression

    Retourne
    --------
    agent   : QLearningAgent entraîné
    history : dict avec toutes les métriques d'entraînement
    """
    if params is None:
        params = DEFAULT_PARAMS.copy()

    scenario  = SCENARIOS[scenario_name]
    env       = Intersection(lambdas=scenario['lambdas'])
    agent     = QLearningAgent(
        alpha         = params['alpha'],
        gamma         = params['gamma'],
        epsilon       = params['epsilon'],
        epsilon_min   = params['epsilon_min'],
        epsilon_decay = params['epsilon_decay'],
    )
    n_episodes = params['n_episodes']

    # Historiques
    rewards_hist    = []
    epsilon_hist    = []
    td_error_hist   = []
    states_visited  = []
    avg_waiting_hist = []

    if verbose:
        print(f"\n{'═'*60}")
        print(f"  Entraînement — {scenario['description']}")
        print(f"  α={params['alpha']}  γ={params['gamma']}  "
              f"ε_decay={params['epsilon_decay']}  "
              f"épisodes={n_episodes}")
        print(f"{'═'*60}")

    for episode in range(n_episodes):
        state = env.reset()
        total_reward = 0.0
        done = False

        while not done:
            # ── Boucle SARS' ─────────────────────────────────────────
            action                        = agent.choose_action(state)
            next_state, reward, done, info = env.step(action)
            agent.update(state, action, reward, next_state, done)
            state        = next_state
            total_reward += reward

        # ── Fin d'épisode ────────────────────────────────────────────
        agent.decay_epsilon()

        metrics = env.get_metrics()
        rewards_hist.append(total_reward)
        epsilon_hist.append(agent.epsilon)
        td_error_hist.append(agent.get_recent_td_error(window=200))
        states_visited.append(len(agent.Q))
        avg_waiting_hist.append(metrics['avg_waiting_per_step'])

        if verbose and (episode + 1) % 200 == 0:
            avg_r = np.mean(rewards_hist[-200:])
            avg_w = np.mean(avg_waiting_hist[-200:])
            print(f"  Ép. {episode+1:4d}/{n_episodes} | "
                  f"Récompense moy: {avg_r:8.1f} | "
                  f"Attente moy: {avg_w:5.2f} | "
                  f"ε={agent.epsilon:.4f} | "
                  f"États vus: {len(agent.Q)}")

    if verbose:
        stats = agent.get_q_stats()
        print(f"\n  ✓ Convergence — {stats['n_states_visited']} états visités")
        print(f"  ✓ Q moyen: {stats['q_mean']:.2f}  std: {stats['q_std']:.2f}")

    history = {
        'rewards'       : rewards_hist,
        'epsilon'       : epsilon_hist,
        'td_error'      : td_error_hist,
        'states_visited': states_visited,
        'avg_waiting'   : avg_waiting_hist,
        'scenario'      : scenario,
        'params'        : params,
    }

    return agent, history


# ════════════════════════════════════════════════════════════════════════
# Visualisation — point 7 de l'énoncé
# ════════════════════════════════════════════════════════════════════════

def plot_training(history, scenario_name, save_dir='figures'):
    """
    Génère 4 graphiques de convergence (point 7 de l'énoncé) :
      1. Récompense cumulée + moyenne mobile
      2. Décroissance de epsilon
      3. Erreur TD moyenne (indicateur de convergence)
      4. Nombre d'états visités (exploration de l'espace)
    """
    os.makedirs(save_dir, exist_ok=True)
    rewards  = history['rewards']
    epsilons = history['epsilon']
    td_errs  = history['td_error']
    states   = history['states_visited']
    color    = history['scenario']['color']
    n_ep     = len(rewards)

    fig = plt.figure(figsize=(14, 10))
    fig.suptitle(
        f"Convergence Q-Learning — {history['scenario']['description']}\n"
        f"α={history['params']['alpha']}  "
        f"γ={history['params']['gamma']}  "
        f"ε_decay={history['params']['epsilon_decay']}",
        fontsize=13, fontweight='bold'
    )
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.35)

    # ── 1. Récompense ────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(rewards, alpha=0.25, color=color, linewidth=0.8, label='Brut')
    window = 50
    smooth = np.convolve(rewards, np.ones(window)/window, mode='valid')
    ax1.plot(range(window-1, n_ep), smooth, color=color,
             linewidth=2, label=f'Moy. mobile ({window} ép.)')
    ax1.axhline(np.mean(rewards[-200:]), color='red', linestyle='--',
                linewidth=1, alpha=0.7, label=f'Moy. finale: {np.mean(rewards[-200:]):.0f}')
    ax1.set_xlabel('Épisode')
    ax1.set_ylabel('Récompense cumulée')
    ax1.set_title('Récompense par épisode')
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    # ── 2. Epsilon ───────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(epsilons, color='#E85D24', linewidth=1.5)
    ax2.fill_between(range(n_ep), epsilons, alpha=0.15, color='#E85D24')
    ax2.set_xlabel('Épisode')
    ax2.set_ylabel('ε (epsilon)')
    ax2.set_title('Décroissance de l\'exploration (ε-decay)')
    ax2.set_ylim(0, 1.05)
    ax2.grid(True, alpha=0.3)
    # Annoter le point où ε atteint 0.1
    idx_01 = next((i for i, e in enumerate(epsilons) if e <= 0.1), n_ep-1)
    ax2.axvline(idx_01, color='gray', linestyle=':', linewidth=1)
    ax2.annotate(f'ε=0.1\n(ép. {idx_01})',
                 xy=(idx_01, 0.1), xytext=(idx_01+50, 0.25),
                 fontsize=7, arrowprops=dict(arrowstyle='->', color='gray'))

    # ── 3. Erreur TD ─────────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.plot(td_errs, color='#BA7517', linewidth=1.2, alpha=0.8)
    td_smooth = np.convolve(td_errs, np.ones(30)/30, mode='valid')
    ax3.plot(range(29, n_ep), td_smooth, color='#412402', linewidth=2)
    ax3.set_xlabel('Épisode')
    ax3.set_ylabel('|Erreur TD| moyenne')
    ax3.set_title('Erreur TD — indicateur de convergence\n(doit tendre vers 0)')
    ax3.grid(True, alpha=0.3)

    # ── 4. États visités ─────────────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.plot(states, color='#0F6E56', linewidth=1.5)
    ax4.axhline(1875, color='red', linestyle='--', linewidth=1,
                label='Espace total (1875 états)', alpha=0.7)
    ax4.set_xlabel('Épisode')
    ax4.set_ylabel('Nombre d\'états visités')
    ax4.set_title('Couverture de l\'espace d\'états')
    ax4.legend(fontsize=8)
    ax4.grid(True, alpha=0.3)

    path = os.path.join(save_dir, f'convergence_{scenario_name}.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  → Courbe sauvegardée : {path}")


def plot_q_table_heatmap(agent, scenario_name, save_dir='figures'):
    """
    Visualise la table Q — point 7 de l'énoncé.

    Pour chaque phase (0, 1, 2), affiche la valeur max Q(s,*)
    et l'action préférée en fonction des niveaux de files
    (agrégé sur toutes les combinaisons possibles).

    La heatmap montre quelles configurations d'états sont
    les mieux "comprises" par l'agent.
    """
    os.makedirs(save_dir, exist_ok=True)
    N = Intersection.N_LEVELS  # 5

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    fig.suptitle(f'Table Q — {scenario_name}\n'
                 f'Valeur max Q(s,*) et action préférée',
                 fontsize=13, fontweight='bold')

    phase_names = ['Phase 0 (N/S vert)', 'Phase 1 (E/O vert)', 'Phase 2 (Orange)']

    for phase_idx in range(3):
        # Agréger Q sur les 4 branches → 2D : (NS_total, EO_total)
        max_q_grid     = np.full((N, N), np.nan)
        best_act_grid  = np.full((N, N), np.nan)

        for ns in range(N):    # niveau Nord+Sud agrégé
            for eo in range(N):  # niveau Est+Ouest agrégé
                vals = []
                acts = []
                # Toutes les combinaisons (q_N, q_S) telles que disc(qN)+disc(qS) ~ ns
                for q_n in range(N):
                    for q_s in range(N):
                        for q_e in range(N):
                            for q_o in range(N):
                                state = (q_n, q_s, q_e, q_o, phase_idx)
                                if state in agent.Q:
                                    q_vals = agent.Q[state]
                                    vals.append(np.max(q_vals))
                                    acts.append(np.argmax(q_vals))
                if vals:
                    max_q_grid[ns, eo]    = np.mean(vals)
                    best_act_grid[ns, eo] = np.round(np.mean(acts))

        # Heatmap des valeurs Q
        ax_q = axes[0, phase_idx]
        mask = np.isnan(max_q_grid)
        display = np.where(mask, 0, max_q_grid)
        im = ax_q.imshow(display, cmap='RdYlGn', aspect='auto',
                         vmin=np.nanmin(max_q_grid) if not np.all(mask) else -1,
                         vmax=0)
        plt.colorbar(im, ax=ax_q, shrink=0.8)
        ax_q.set_title(phase_names[phase_idx], fontsize=10)
        ax_q.set_xlabel('Niveau E/O (0=vide, 4=saturé)')
        ax_q.set_ylabel('Niveau N/S (0=vide, 4=saturé)')
        ax_q.set_xticks(range(N))
        ax_q.set_yticks(range(N))

        # Heatmap des actions préférées
        ax_a = axes[1, phase_idx]
        display_a = np.where(np.isnan(best_act_grid), -1, best_act_grid)
        im2 = ax_a.imshow(display_a, cmap='coolwarm', aspect='auto',
                          vmin=0, vmax=1)
        plt.colorbar(im2, ax=ax_a, shrink=0.8,
                     ticks=[0, 1], label='0=maintenir  1=changer')
        ax_a.set_title(f'Action préférée — {phase_names[phase_idx]}', fontsize=10)
        ax_a.set_xlabel('Niveau E/O')
        ax_a.set_ylabel('Niveau N/S')
        ax_a.set_xticks(range(N))
        ax_a.set_yticks(range(N))

    plt.tight_layout()
    path = os.path.join(save_dir, f'q_table_{scenario_name}.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  → Table Q sauvegardée : {path}")


def sensitivity_analysis(scenario_name, save_dir='figures'):
    """
    Analyse de sensibilité aux hyperparamètres — point 9 de l'énoncé.
    Compare différentes valeurs de α et ε_decay sur le même scénario.
    Génère des courbes comparatives.
    """
    os.makedirs(save_dir, exist_ok=True)
    print(f"\n{'─'*50}")
    print(f"  Analyse de sensibilité — {scenario_name}")
    print(f"{'─'*50}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f'Analyse de sensibilité — {SCENARIOS[scenario_name]["description"]}',
                 fontsize=12, fontweight='bold')

    # ── Test de différents α ─────────────────────────────────────────
    alphas = [0.01, 0.05, 0.1, 0.3, 0.5]
    colors_a = ['#042C53', '#185FA5', '#378ADD', '#85B7EB', '#B5D4F4']
    ax1 = axes[0]
    for alpha, color in zip(alphas, colors_a):
        p = DEFAULT_PARAMS.copy()
        p['alpha'] = alpha
        p['n_episodes'] = 1000  # moins d'épisodes pour la rapidité
        _, hist = train_agent(scenario_name, params=p, verbose=False)
        window = 30
        smooth = np.convolve(hist['rewards'], np.ones(window)/window, mode='valid')
        ax1.plot(smooth, color=color, linewidth=1.5, label=f'α={alpha}')
        print(f"  α={alpha:.2f} → récompense finale moy: "
              f"{np.mean(hist['rewards'][-100:]):.1f}")
    ax1.set_xlabel('Épisode')
    ax1.set_ylabel('Récompense (moy. mobile 30 ép.)')
    ax1.set_title('Influence du taux d\'apprentissage α')
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)

    # ── Test de différents ε_decay ───────────────────────────────────
    decays = [0.990, 0.995, 0.998, 0.999]
    colors_d = ['#26215C', '#534AB7', '#7F77DD', '#AFA9EC']
    ax2 = axes[1]
    for decay, color in zip(decays, colors_d):
        p = DEFAULT_PARAMS.copy()
        p['epsilon_decay'] = decay
        p['n_episodes'] = 1000
        _, hist = train_agent(scenario_name, params=p, verbose=False)
        window = 30
        smooth = np.convolve(hist['rewards'], np.ones(window)/window, mode='valid')
        ax2.plot(smooth, color=color, linewidth=1.5, label=f'decay={decay}')
        print(f"  decay={decay} → récompense finale moy: "
              f"{np.mean(hist['rewards'][-100:]):.1f}")
    ax2.set_xlabel('Épisode')
    ax2.set_ylabel('Récompense (moy. mobile 30 ép.)')
    ax2.set_title('Influence de la décroissance de ε')
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)

    path = os.path.join(save_dir, f'sensitivity_{scenario_name}.png')
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  → Sensibilité sauvegardée : {path}")


# ════════════════════════════════════════════════════════════════════════
# Point d'entrée
# ════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    os.makedirs('figures', exist_ok=True)

    for name in SCENARIOS:
        print(f'\n{"═"*60}')
        print(f'  SCÉNARIO : {name}')
        print(f'{"═"*60}')

        # 1. Entraînement principal
        agent, history = train_agent(name, verbose=True)

        # 2. Sauvegarde de l'agent
        os.makedirs('saved_agents', exist_ok=True)
        agent.save(f'saved_agents/agent_{name}.pkl')

        # 3. Courbes de convergence (point 7)
        plot_training(history, name)

        # 4. Visualisation table Q (point 7)
        plot_q_table_heatmap(agent, name)

    # 5. Analyse de sensibilité (point 9)
    sensitivity_analysis('balanced')
    sensitivity_analysis('asymmetric')

    print('\n✓ Entraînement terminé. Fichiers dans figures/ et saved_agents/')