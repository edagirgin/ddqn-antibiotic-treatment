"""
Figure 1: Training Curves
Shows DDQN training progress over time
"""

import numpy as np
import matplotlib.pyplot as plt
import os

os.makedirs('figures', exist_ok=True)

def load_training_logs(log_path='./logs/ddqn/evaluations.npz'):
    """Load training evaluation logs"""
    try:
        data = np.load(log_path)
        
        print(f"Loaded: {log_path}")
        print(f"Available keys: {list(data.keys())}")
        
        timesteps = np.array(data['timesteps']).flatten()
        results = np.array(data['results'])
        ep_lengths = np.array(data['ep_lengths'])
        
        print(f"Timesteps shape: {timesteps.shape}")
        print(f"Results shape: {results.shape}")
        print(f"Episode lengths shape: {ep_lengths.shape}")
        
        # Results and ep_lengths are (n_eval_points, n_eval_episodes)
        # We need to compute mean across episodes for each evaluation point
        
        if results.ndim == 2:
            # Shape is (n_eval_points, n_eval_episodes)
            mean_results = np.mean(results, axis=1)
            mean_lengths = np.mean(ep_lengths, axis=1)
            print(f"\nComputed means:")
            print(f"  Mean results shape: {mean_results.shape}")
            print(f"  Mean lengths shape: {mean_lengths.shape}")
        elif results.ndim == 1:
            # Already flattened, reshape based on timesteps
            n_eval_points = len(timesteps)
            n_eval_episodes = len(results) // n_eval_points
            
            print(f"\nReshaping data:")
            print(f"  Evaluation points: {n_eval_points}")
            print(f"  Episodes per evaluation: {n_eval_episodes}")
            
            results_reshaped = results.reshape(n_eval_points, n_eval_episodes)
            lengths_reshaped = ep_lengths.reshape(n_eval_points, n_eval_episodes)
            
            mean_results = np.mean(results_reshaped, axis=1)
            mean_lengths = np.mean(lengths_reshaped, axis=1)
            
            print(f"  Mean results shape: {mean_results.shape}")
            print(f"  Mean lengths shape: {mean_lengths.shape}")
        else:
            raise ValueError(f"Unexpected results shape: {results.shape}")
        
        return {
            'timesteps': timesteps,
            'results': mean_results,
            'ep_lengths': mean_lengths
        }
        
    except FileNotFoundError:
        print(f"ERROR: {log_path} not found")
        print("Make sure you have trained the model with EvalCallback")
        return None
    except Exception as e:
        print(f"ERROR loading logs: {e}")
        import traceback
        traceback.print_exc()
        return None


def plot_training_curves(log_data):
    """Plot training curves: reward and episode length over time"""
    
    if log_data is None:
        return
    
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    
    timesteps = log_data['timesteps']
    rewards = log_data['results']
    lengths = log_data['ep_lengths']
    
    print(f"\nPlotting {len(timesteps)} evaluation points")
    print(f"Timestep range: {timesteps[0]} to {timesteps[-1]}")
    print(f"Reward range: {np.min(rewards):.2f} to {np.max(rewards):.2f}")
    print(f"Length range: {np.min(lengths):.2f} to {np.max(lengths):.2f}")
    
    # Verify shapes match
    if len(timesteps) != len(rewards) or len(timesteps) != len(lengths):
        print(f"ERROR: Shape mismatch!")
        print(f"  timesteps: {len(timesteps)}")
        print(f"  rewards: {len(rewards)}")
        print(f"  lengths: {len(lengths)}")
        return
    
    # Smooth curves using moving average
    window = min(5, len(rewards))
    
    if len(rewards) >= window:
        rewards_smooth = np.convolve(rewards, np.ones(window)/window, mode='valid')
        lengths_smooth = np.convolve(lengths, np.ones(window)/window, mode='valid')
        timesteps_smooth = timesteps[:len(rewards_smooth)]
    else:
        rewards_smooth = rewards
        lengths_smooth = lengths
        timesteps_smooth = timesteps
        print(f"Warning: Only {len(rewards)} points, skipping smoothing")
    
    # Plot 1: Mean reward
    axes[0].plot(timesteps, rewards, alpha=0.3, color='blue', label='Raw', linewidth=1)
    if len(rewards) >= window:
        axes[0].plot(timesteps_smooth, rewards_smooth, color='darkblue', 
                     linewidth=2.5, label='Smoothed (window=5)')
    axes[0].axhline(y=0, color='red', linestyle='--', alpha=0.5, label='Zero baseline')
    axes[0].set_xlabel('Training Timesteps', fontsize=12)
    axes[0].set_ylabel('Mean Evaluation Reward', fontsize=12)
    axes[0].set_title('Double DQN Training Progress: Reward', fontsize=14, fontweight='bold')
    axes[0].legend(loc='lower right')
    axes[0].grid(True, alpha=0.3)
    
    # Plot 2: Episode length
    axes[1].plot(timesteps, lengths, alpha=0.3, color='green', label='Raw', linewidth=1)
    if len(lengths) >= window:
        axes[1].plot(timesteps_smooth, lengths_smooth, color='darkgreen', 
                     linewidth=2.5, label='Smoothed (window=5)')
    axes[1].set_xlabel('Training Timesteps', fontsize=12)
    axes[1].set_ylabel('Mean Episode Length (days)', fontsize=12)
    axes[1].set_title('Double DQN Training Progress: Treatment Duration', fontsize=14, fontweight='bold')
    axes[1].legend(loc='upper right')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('figures/1_training_curves.png', dpi=300, bbox_inches='tight')
    print("\nSaved: figures/1_training_curves.png")
    plt.close()


if __name__ == "__main__":
    print("Generating Figure 1: Training Curves")
    print("-" * 50)
    
    log_data = load_training_logs()
    
    if log_data:
        plot_training_curves(log_data)
        print("\nSuccess!")
    else:
        print("\nFailed: No training logs found")