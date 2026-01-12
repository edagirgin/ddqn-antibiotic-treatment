"""
Figure 5: Episode Trajectories
Shows sample episode evolution for different outcomes
"""
import os, sys
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import DQN
from environments.antibiotic_env import AntibioticResistanceEnv

os.makedirs('figures', exist_ok=True)


def collect_episodes(model, env, n_episodes=100):
    """Collect episode trajectories"""
    print(f"Collecting {n_episodes} episodes...")
    
    episodes = {'cure': [], 'death': [], 'timeout': []}
    
    for ep in range(n_episodes):
        obs, _ = env.reset()
        done = False
        
        trajectory = {
            'infection': [obs[0]],
            'resistance': [obs[1]],
            'actions': []
        }
        
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            action = int(action)
            trajectory['actions'].append(action)
            
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            trajectory['infection'].append(obs[0])
            trajectory['resistance'].append(obs[1])
        
        # Classify outcome
        if obs[0] < 10:
            outcome = 'cure'
        elif obs[0] >= 100:
            outcome = 'death'
        else:
            outcome = 'timeout'
        
        episodes[outcome].append(trajectory)
    
    return episodes


def plot_episode_trajectories(episodes):
    """Plot infection and resistance trajectories for sample episodes"""
    
    # Select one episode of each type
    samples = []
    labels = []
    
    if episodes['cure']:
        samples.append(episodes['cure'][0])
        labels.append('Cured')
    
    if episodes['death']:
        samples.append(episodes['death'][0])
        labels.append('Death')
    
    if episodes['timeout']:
        samples.append(episodes['timeout'][0])
        labels.append('Timeout')
    
    if not samples:
        print("No episodes to plot!")
        return
    
    n_samples = len(samples)
    fig, axes = plt.subplots(n_samples, 2, figsize=(14, 4*n_samples))
    
    if n_samples == 1:
        axes = axes.reshape(1, -1)
    
    action_names = ['Wait', 'Narrow', 'Broad', 'Reserve']
    action_colors = ['gray', 'blue', 'green', 'red']
    
    for idx, (ep, label) in enumerate(zip(samples, labels)):
        days = range(len(ep['infection']))
        
        # Plot 1: Infection trajectory
        axes[idx, 0].plot(days, ep['infection'], 
                          marker='o', linewidth=2, markersize=5, color='darkred')
        axes[idx, 0].axhline(y=10, color='green', linestyle='--', 
                             alpha=0.5, label='Cure threshold', linewidth=2)
        axes[idx, 0].axhline(y=100, color='red', linestyle='--', 
                             alpha=0.5, label='Death threshold', linewidth=2)
        axes[idx, 0].set_xlabel('Day', fontsize=12)
        axes[idx, 0].set_ylabel('Infection Severity', fontsize=12)
        axes[idx, 0].set_title(f'Outcome: {label} - Infection Trajectory', 
                               fontsize=14, fontweight='bold')
        axes[idx, 0].legend(loc='best')
        axes[idx, 0].grid(True, alpha=0.3)
        axes[idx, 0].set_ylim(-5, 105)
        
        # Add action markers
        for day in range(len(ep['actions'])):
            action = ep['actions'][day]
            axes[idx, 0].scatter(day, ep['infection'][day], 
                                 c=action_colors[action], s=150, alpha=0.7,
                                 edgecolors='black', linewidth=2, zorder=5)
        
        # Create legend for actions
        from matplotlib.patches import Patch
        legend_elements = [Patch(facecolor=action_colors[i], 
                                 edgecolor='black', label=action_names[i]) 
                          for i in range(4)]
        axes[idx, 0].legend(handles=legend_elements, loc='upper right', 
                           title='Actions', fontsize=9)
        
        # Plot 2: Resistance trajectory
        axes[idx, 1].plot(days, ep['resistance'], 
                          marker='s', linewidth=2, markersize=5, color='darkblue')
        axes[idx, 1].set_xlabel('Day', fontsize=12)
        axes[idx, 1].set_ylabel('Resistance Level', fontsize=12)
        axes[idx, 1].set_title(f'Outcome: {label} - Resistance Evolution', 
                               fontsize=14, fontweight='bold')
        axes[idx, 1].grid(True, alpha=0.3)
        axes[idx, 1].set_ylim(-0.05, 1.05)
        
        # Add action colors as background
        for day in range(len(ep['actions'])):
            action = ep['actions'][day]
            axes[idx, 1].axvspan(day-0.4, day+0.4, 
                                 alpha=0.2, color=action_colors[action])
    
    plt.tight_layout()
    plt.savefig('figures/5_episode_trajectories.png', dpi=300, bbox_inches='tight')
    print("\nSaved: figures/5_episode_trajectories.png")
    plt.close()


if __name__ == "__main__":
    print("Generating Figure 5: Episode Trajectories")
    print("-" * 50)
    
    env = AntibioticResistanceEnv()
    
    try:
        model = DQN.load("models/ddqn/best_model.zip", env=env)
        print("Loaded: models/ddqn/best_model.zip\n")
    except FileNotFoundError:
        model = DQN.load("models/ddqn_final.zip", env=env)
        print("Loaded: models/ddqn_final.zip\n")
    
    episodes = collect_episodes(model, env, n_episodes=100)
    
    print(f"\nCollected episodes:")
    print(f"  Cures: {len(episodes['cure'])}")
    print(f"  Deaths: {len(episodes['death'])}")
    print(f"  Timeouts: {len(episodes['timeout'])}")
    
    plot_episode_trajectories(episodes)
    
    print("\nSuccess!")