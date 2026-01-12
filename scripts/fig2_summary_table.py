"""
Figure 2: Summary Table
Comprehensive statistics comparison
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


def evaluate_complete(strategy_fn, strategy_name, env, n_episodes=500):
    """Get all metrics"""
    outcomes = Counter()
    resistances = []
    lengths = []
    
    for _ in range(n_episodes):
        obs, _ = env.reset()
        done = False
        steps = 0
        
        while not done:
            if callable(strategy_fn):
                action = strategy_fn(obs)
            else:
                action, _ = strategy_fn.predict(obs, deterministic=True)
                action = int(action)
            
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            steps += 1
        
        lengths.append(steps)
        resistances.append(obs[1])
        
        if obs[0] < 10:
            outcomes['cure'] += 1
        elif obs[0] >= 100:
            outcomes['death'] += 1
        else:
            outcomes['timeout'] += 1
    
    return {
        'cure': outcomes['cure'] / n_episodes * 100,
        'death': outcomes['death'] / n_episodes * 100,
        'timeout': outcomes['timeout'] / n_episodes * 100,
        'resistance': np.mean(resistances) * 100,
        'length': np.mean(lengths)
    }


def plot_summary_table(results):
    """Generate summary statistics table as image"""
    
    fig, ax = plt.subplots(1, 1, figsize=(14, 6))
    ax.axis('tight')
    ax.axis('off')
    
    strategies = list(results.keys())
    
    # Build table data
    table_data = []
    for name in strategies:
        row = [
            name,
            f"{results[name]['cure']:.1f}%",
            f"{results[name]['death']:.1f}%",
            f"{results[name]['timeout']:.1f}%",
            f"{results[name]['resistance']:.1f}%",
            f"{results[name]['length']:.1f}"
        ]
        table_data.append(row)
    
    columns = ['Strategy', 'Cure Rate', 'Death Rate', 'Timeout Rate', 
               'Avg Resistance', 'Avg Length (days)']
    
    table = ax.table(cellText=table_data, colLabels=columns, 
                     cellLoc='center', loc='center',
                     colWidths=[0.18, 0.15, 0.15, 0.15, 0.17, 0.20])
    
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 2.2)
    
    # Color header
    for i in range(len(columns)):
        cell = table[(0, i)]
        cell.set_facecolor('#4CAF50')
        cell.set_text_props(weight='bold', color='white')
    
    # Color DDQN row
    ddqn_row = len(strategies)
    for i in range(len(columns)):
        cell = table[(ddqn_row, i)]
        cell.set_facecolor('#FFE082')
        cell.set_text_props(weight='bold')
    
    # Alternate row colors
    for i in range(1, len(strategies)):
        for j in range(len(columns)):
            if i % 2 == 0:
                table[(i, j)].set_facecolor('#f5f5f5')
    
    plt.title('Performance Summary: DDQN vs Baseline Strategies', 
              fontsize=15, fontweight='bold', pad=25)
    
    plt.savefig('figures/2_summary_table.png', dpi=300, bbox_inches='tight')
    print("\nSaved: figures/2_summary_table.png")
    plt.close()


if __name__ == "__main__":
    print("Generating Figure 8: Summary Table")
    print("-" * 50)
    
    env = AntibioticResistanceEnv()
    
    try:
        model = DQN.load("models/ddqn_best/best_model.zip", env=env)
        print("Loaded: models/ddqn/best_model.zip\n")
    except FileNotFoundError:
        model = DQN.load("models/ddqn_final.zip", env=env)
        print("Loaded: models/ddqn_final.zip\n")
    
    print("Evaluating strategies (complete metrics)...")
    
    results = {}
    
    print("  Random...")
    results['Random'] = evaluate_complete(
        lambda obs: np.random.randint(4), 'Random', env, 500)
    
    print("  Always Narrow...")
    results['Always Narrow'] = evaluate_complete(
        lambda obs: 1, 'Always Narrow', env, 500)
    
    print("  Always Broad...")
    results['Always Broad'] = evaluate_complete(
        lambda obs: 2, 'Always Broad', env, 500)
    
    print("  Always Reserve...")
    results['Always Reserve'] = evaluate_complete(
        lambda obs: 3, 'Always Reserve', env, 500)
    
    print("  DDQN...")
    results['DDQN'] = evaluate_complete(model, 'DDQN', env, 1000)
    
    plot_summary_table(results)
    
    print("\nSuccess")