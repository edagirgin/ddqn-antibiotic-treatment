"""
Figure 4: Learned Policy in Visited States
Shows which antibiotics the agent actually uses across states encountered during episodes
"""
import os, sys
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
import os
from stable_baselines3 import DQN
from environments.antibiotic_env import AntibioticResistanceEnv
from collections import Counter

os.makedirs('figures', exist_ok=True)


def collect_state_action_pairs(model, env, n_episodes=1000):
    """Collect actual state-action pairs from evaluation episodes"""
    
    states = []
    actions = []
    
    for ep in range(n_episodes):
        obs, _ = env.reset()
        done = False
        
        while not done:
            states.append(obs.copy())
            action, _ = model.predict(obs, deterministic=True)
            actions.append(int(action))
            obs, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
    
    return np.array(states), np.array(actions)


def plot_visited_states_policy(states, actions):
    """Create heatmap showing policy in actually-visited states"""
    
    # Define grid
    n_bins = 50
    infection_bins = np.linspace(20, 95, n_bins)
    resistance_bins = np.linspace(0.05, 0.95, n_bins)
    
    # Create grid to store most common action per cell
    action_votes = np.zeros((n_bins, n_bins, 4))
    
    # Bin states and count actions
    for state, action in zip(states, actions):
        inf_idx = np.digitize(state[0], infection_bins) - 1
        res_idx = np.digitize(state[1], resistance_bins) - 1
        inf_idx = np.clip(inf_idx, 0, n_bins - 1)
        res_idx = np.clip(res_idx, 0, n_bins - 1)
        action_votes[inf_idx, res_idx, action] += 1
    
    # Majority vote per cell
    total_visits = np.sum(action_votes, axis=2)
    policy_grid = np.argmax(action_votes, axis=2)
    masked_policy = np.ma.masked_where(total_visits == 0, policy_grid)
    
    # Count usage
    visited_mask = total_visits > 0
    action_counts = [np.sum((policy_grid == a) & visited_mask) for a in range(4)]
    total_visited = np.sum(visited_mask)
    
    # Create figure
    fig, ax = plt.subplots(1, 1, figsize=(12, 9))
    
    # Colormap
    colors = ['#E8E8E8', '#4A90E2', '#50C878', '#E74C3C']
    cmap = ListedColormap(colors)
    bounds = [-0.5, 0.5, 1.5, 2.5, 3.5]
    norm = BoundaryNorm(bounds, cmap.N)
    
    # Plot
    im = ax.imshow(
        masked_policy,
        origin='lower',
        aspect='auto',
        cmap=cmap,
        norm=norm,
        extent=[0.05, 0.95, 20, 95],
        interpolation='nearest'
    )
    
    # Labels
    ax.set_xlabel('Resistance Level', fontsize=14, fontweight='bold')
    ax.set_ylabel('Infection Severity', fontsize=14, fontweight='bold')
    ax.set_title('DDQN Policy in Actually-Visited States\n(1,000 Episodes)', 
                 fontsize=16, fontweight='bold', pad=20)
    
    # Legend
    action_names = ['Wait', 'Narrow', 'Broad', 'Reserve']
    legend_elements = [
        Patch(facecolor=colors[i], edgecolor='black', linewidth=1.5, label=action_names[i])
        for i in range(4)
    ] + [Patch(facecolor='white', edgecolor='black', linewidth=1.5, label='Never visited')]
    
    ax.legend(
        handles=legend_elements,
        loc='upper left',
        fontsize=12,
        framealpha=0.95,
        edgecolor='black',
        title='Antibiotic',
        title_fontsize=13
    )
    
    # Stats box
    stats_text = "Usage:\n" + "\n".join([
        f"{action_names[i]}: {action_counts[i]/total_visited*100:.1f}%"
        for i in range(4)
    ])
    
    ax.text(
        0.98, 0.02, stats_text,
        transform=ax.transAxes,
        fontsize=11,
        verticalalignment='bottom',
        horizontalalignment='right',
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.95, 
                  edgecolor='black', linewidth=1.5),
        family='monospace'
    )
    
    ax.grid(False)
    
    plt.tight_layout()
    plt.savefig('figures/4_policy_heatmap.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    return action_counts, total_visited


if __name__ == "__main__":
    print("Generating Figure 4: Policy Heatmap (Visited States)")
    
    # Load model
    env = AntibioticResistanceEnv()
    try:
        model = DQN.load("models/ddqn/best_model.zip", env=env)
    except FileNotFoundError:
        model = DQN.load("models/ddqn_final.zip", env=env)
    
    # Collect data
    print("Collecting 1,000 episodes...")
    states, actions = collect_state_action_pairs(model, env, n_episodes=1000)
    
    # Generate figure
    print("Generating heatmap...")
    action_counts, total_visited = plot_visited_states_policy(states, actions)
    
    # Print results
    action_names = ['Wait', 'Narrow', 'Broad', 'Reserve']
    print("\nAction usage:")
    for i in range(4):
        pct = action_counts[i] / total_visited * 100
        print(f"  {action_names[i]:10s}: {pct:5.1f}%")
    
    print("\nSaved: figures/4_policy_heatmap.png")
