"""
Figure 3: Action Distribution
Compares action selection patterns across strategies
"""
import os, sys
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import DQN
from environments.antibiotic_env import AntibioticResistanceEnv
from collections import Counter

os.makedirs('figures', exist_ok=True)


def get_ddqn_actions(model, env, n_episodes=1000):
    """Get DDQN action distribution"""
    print(f"Collecting DDQN actions ({n_episodes} episodes)...")
    
    action_counts = Counter()
    
    for ep in range(n_episodes):
        if (ep + 1) % 200 == 0:
            print(f"  Progress: {ep + 1}/{n_episodes}")
        
        obs, _ = env.reset()
        done = False
        
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            action = int(action)  # FIX: Convert to int
            action_counts[action] += 1
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
    
    total = sum(action_counts.values())
    return [action_counts[i] / total for i in range(4)]


def plot_action_distribution(ddqn_actions):
    """Compare action distributions - 2 tables only"""
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    action_names = ['Wait', 'Narrow', 'Broad', 'Reserve']
    
    # Define baseline action distributions
    all_distributions = {
        'Random': [0.25, 0.25, 0.25, 0.25],
        'DDQN': ddqn_actions
    }
    
    colors = ['lightgray', 'skyblue', 'lightgreen', 'orange']
    
    for idx, (name, dist) in enumerate(all_distributions.items()):
        bars = axes[idx].bar(action_names, [d*100 for d in dist], 
                            color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
        axes[idx].set_title(f'{name}', fontsize=14, fontweight='bold')
        axes[idx].set_ylabel('Frequency (%)', fontsize=12)
        axes[idx].set_ylim(0, 105)
        axes[idx].grid(axis='y', alpha=0.3)
        
        # Add percentage labels
        for bar, val in zip(bars, dist):
            height = bar.get_height()
            if height > 2:
                axes[idx].text(bar.get_x() + bar.get_width()/2., height/2,
                              f'{val*100:.1f}%', ha='center', va='center',
                              fontsize=11, fontweight='bold', 
                              color='black')
    
    plt.suptitle('Action Distribution Comparison', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig('figures/3_action_distributions.png', dpi=300, bbox_inches='tight')
    print("\nSaved: figures/3_action_distribution.png")
    plt.close()


if __name__ == "__main__":
    print("Generating Figure 3: Action Distribution")
    print("-" * 50)
    
    # Load environment and model
    env = AntibioticResistanceEnv()
    
    try:
        model = DQN.load("models/ddqn/best_model.zip", env=env)
        print("Loaded: models/ddqn/best_model.zip\n")
    except FileNotFoundError:
        try:
            model = DQN.load("models/ddqn_final.zip", env=env)
            print("Loaded: models/ddqn_final.zip\n")
        except FileNotFoundError:
            print("ERROR: No trained model found!")
            exit(1)
    
    # Get DDQN actions
    ddqn_actions = get_ddqn_actions(model, env, n_episodes=1000)
    
    # Plot
    plot_action_distribution(ddqn_actions)
    
    print("\nSuccess")
    print("\nDDQN Action Distribution:")
    action_names = ['Wait', 'Narrow', 'Broad', 'Reserve']
    for name, pct in zip(action_names, ddqn_actions):
        print(f"  {name:8s}: {pct*100:5.1f}%")