"""
Figure 6: Pareto Front
Scatter plot showing cure rate vs resistance trade-off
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


def evaluate_full_metrics(strategy_fn, strategy_name, env, n_episodes=1000):
    """Get cure rate and resistance"""
    outcomes = Counter()
    resistances = []
    
    for _ in range(n_episodes):
        obs, _ = env.reset()
        done = False
        
        while not done:
            if callable(strategy_fn):
                action = strategy_fn(obs)
            else:
                action, _ = strategy_fn.predict(obs, deterministic=True)
                action = int(action)
            
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
        
        resistances.append(obs[1])
        
        if obs[0] < 10:
            outcomes['cure'] += 1
        elif obs[0] >= 100:
            outcomes['death'] += 1
        else:
            outcomes['timeout'] += 1
    
    return {
        'cure_rate': outcomes['cure'] / n_episodes * 100,
        'resistance': np.mean(resistances) * 100
    }


def plot_pareto_front(results):
    """Scatter plot showing trade-off"""
    
    fig, ax = plt.subplots(1, 1, figsize=(10, 10))
    
    strategies = list(results.keys())
    cure_rates = [results[s]['cure_rate'] for s in strategies]
    resistances = [results[s]['resistance'] for s in strategies]
    
    colors = ['gray', 'blue', 'green', 'orange', 'purple']
    sizes = [250] * 5 
    
    for i, (name, cure, resist, color, size) in enumerate(
        zip(strategies, cure_rates, resistances, colors, sizes)
    ):
        ax.scatter(resist, cure, s=size, c=color, alpha=0.7, 
                   edgecolors='black', linewidth=2, label=name, zorder=3)
        
        # Add labels
        offset_x = 6 
        offset_y = 6 
        ax.annotate(name, (resist, cure), 
                    xytext=(offset_x, offset_y), 
                    textcoords='offset points',
                    fontsize=8, fontweight='bold')
    
    ax.set_xlabel('Final Resistance (%)', fontsize=13)
    ax.set_ylabel('Cure Rate (%)', fontsize=13)
    ax.set_title('Cure Rate vs Resistance Trade-off (Pareto Front)', 
                 fontsize=15, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    
    # Set limits
    ax.set_xlim(0,100)
    ax.set_ylim(0, 100)
    
    plt.tight_layout()
    plt.savefig('figures/6_pareto.png', dpi=600, bbox_inches='tight')
    print("\nSaved: figures/6_pareto_front.png")
    plt.close()


if __name__ == "__main__":
    print("Generating Figure 7: Pareto Front")
    print("-" * 50)
    
    env = AntibioticResistanceEnv()
    
    try:
        model = DQN.load("models/ddqn/best_model.zip", env=env)
        print("Loaded: models/ddqn/best_model.zip\n")
    except FileNotFoundError:
        model = DQN.load("models/ddqn_final.zip", env=env)
        print("Loaded: models/ddqn_final.zip\n")
    
    print("Evaluating strategies...")
    
    results = {}
    
    print("  Random...")
    results['Random'] = evaluate_full_metrics(
        lambda obs: np.random.randint(4), 'Random', env, 500)
    
    print("  Always Narrow...")
    results['Always Narrow'] = evaluate_full_metrics(
        lambda obs: 1, 'Always Narrow', env, 500)
    
    print("  Always Broad...")
    results['Always Broad'] = evaluate_full_metrics(
        lambda obs: 2, 'Always Broad', env, 500)
    
    print("  Always Reserve...")
    results['Always Reserve'] = evaluate_full_metrics(
        lambda obs: 3, 'Always Reserve', env, 500)
    
    print("  DDQN...")
    results['DDQN'] = evaluate_full_metrics(model, 'DDQN', env, 1000)
    
    print("\nResults:")
    for name, metrics in results.items():
        print(f"  {name:20s}: {metrics['cure_rate']:5.1f}% cure, "
              f"{metrics['resistance']:5.1f}% resistance")
    
    plot_pareto_front(results)
    
    print("\nSuccess")