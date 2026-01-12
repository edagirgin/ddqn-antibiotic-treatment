"""
Antibiotic Resistance Environment - Simple Baseline Version
This environment simulates antibiotic treatment decisions for bacterial infections,
modeling the trade-off between curing individual patients and preventing antimicrobial
resistance development. 
Designed for training Double DQN agents.
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np


class AntibioticResistanceEnv(gym.Env):
    
    metadata = {"render_modes": []}
    
    def __init__(self):
        super().__init__()
        
        # Episode length limit
        self.max_steps = 50
        
        # State space: [infection, resistance, days]
        low = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        high = np.array([100.0, 1.0, 50.0], dtype=np.float32)
        self.observation_space = spaces.Box(low, high, dtype=np.float32)

        # Action space: {Wait, Narrow, Broad, Reserve}
        self.action_space = spaces.Discrete(4)
        
        # Current state variables
        self.infection = 0.0
        self.resistance = 0.0
        self.days = 0
    
    def reset(self, seed=None, options=None):

        # Rest environment to inital state

        super().reset(seed=seed)

        # Sample inital infection severity (moderate to high) and resistance level (low to moderate)
        self.infection = float(self.np_random.uniform(40, 85))
        self.resistance = float(self.np_random.uniform(0.10, 0.40))

        self.days = 0               # day counter

        return self._get_obs(), {}
    
    def step(self, action: int):

        #Validate action
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action}")
        
        # === Antibiotic effectiveness ===
        # Base antibiotic effects (wait: no effect, narrow: slight, broad: moderate, reserve: highest)
        base_effects = np.array([0.0, 8.0, 15.0, 30.0])
        
        # STATE-DEPENDENT SCALING: Effectiveness depends on infection severity
        if self.infection < 50:  # MILD infection
            severity_multiplier = np.array([1.0, 1.5, 0.9, 0.8])    # Narrow works well, Reserve overkill
            
        elif self.infection < 75:  # MODERATE infection
            severity_multiplier = np.array([1.0, 1.0, 1.2, 1.0])    # Broad works slightly better
            
        else:  # SEVERE infection (75-100)
            severity_multiplier = np.array([1.0, 0.8, 0.9, 1.5])    # Narrow ineffective, Reserve most effective
        
        # Compute effectiveness 
        effective_strength = base_effects * severity_multiplier     # Serverity adjustment
        effectiveness = effective_strength[action] * (1.0 - self.resistance)    # Reduced by resistance proportion
        effectiveness *= self.np_random.uniform(0.80, 1.20)         # Add variability reflect biological uncertainty
        
        # === Natural disease progression ===
        natural_progression = self.np_random.uniform(-2.0, 8.0)
        # Critical threshold: severe infections worsen faster
        if self.infection > 80:
            natural_progression += self.np_random.uniform(0, 5.0)
        # Penalty for waiting with serve infection
        if action == 0 and self.infection > 75:
            natural_progression += 5.0
        
        # === Update infection levels ===
        infection_change = natural_progression - effectiveness
        self.infection = float(np.clip(
            self.infection + infection_change, 0.0, 100.0
        ))
        
        # === Resistance development === 
        resistance_increase = np.array([0.0, 0.020, 0.045, 0.095])      #increases per antibiotic use
        
        # Apply resistance accumulation (always happens with antibiotic use)
        if action > 0:
            resist_change = resistance_increase[action]
            resist_change *= self.np_random.uniform(0.75, 1.25)         # Add +/-25% noise
            self.resistance = float(min(1.0, self.resistance + resist_change))
        
        self.days += 1      # Increase day counter
        
        # Coumpute reward and check termination
        reward, terminated, truncated = self._compute_reward(action)   
        # Package info
        info = {
            "infection": self.infection,
            "resistance": self.resistance,
            "days": self.days
        }
        
        return self._get_obs(), reward, terminated, truncated, info
    
    def _compute_reward(self, action: int):
        """
        Compute reward signal based on current state and action

        Reward structure designed to balance multiple objectives:
        1. Primary goal: Cure patient (terminal +100)
        2. Secondary goals: Fast cure (efficiency) + low resistance (stewardship)
        3. Constraint: Discourage reserve overuse (step penalty)
        """
        reward = 0.0
        terminated = False
        truncated = False
        
        # Step penalty to discourage reserve antibiotic overuse
        if action == 3:
            reward -= 5.0
        
        # === Terminal Outcomes ===
        if self.infection < 10.0:       
            reward += 100.0         # Cured of infection < 10
            
            # Efficiency bonus
            if self.days <= 8:
                reward += 40.0
            elif self.days <= 12:
                reward += 25.0
            elif self.days <= 16:
                reward += 10.0
            
            # Stewardship bonus: Reward low resistance
            if self.resistance < 0.50:
                reward += 30.0
            elif self.resistance < 0.65:
                reward += 15.0
            terminated = True
            
        elif self.infection >= 100.0:   # Death
            reward = -100.0
            terminated = True
            
        elif self.days >= self.max_steps:   # Timeout
            reward = -80.0
            truncated = True
        
        return reward, terminated, truncated
    
    def _get_obs(self):     # Gather info
        return np.array([self.infection, self.resistance, self.days], 
                       dtype=np.float32)
    
    def render(self):       # Print out info
        print(
            f"Day {self.days:2d} | "
            f"Infection: {self.infection:5.1f} | "
            f"Resistance: {self.resistance:5.1%}"
        )

# === DIAGNOSTIC FUNCTIONS ===

def test_random_policy(n_episodes=1000, verbose=True):
    """Test environment with random policy"""
    from collections import Counter
    
    env = AntibioticResistanceEnv()
    outcomes = Counter()
    stats = {
        'resistance': [],
        'episode_length': [],
        'actions': Counter()
    }
    
    for _ in range(n_episodes):
        obs, _ = env.reset()
        done = False
        steps = 0
        
        while not done:
            action = env.action_space.sample()
            stats['actions'][action] += 1
            
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            steps += 1
        
        stats['episode_length'].append(steps)
        stats['resistance'].append(obs[1])
        
        if obs[0] < 10:
            outcomes['cure'] += 1
        elif obs[0] >= 100:
            outcomes['death'] += 1
        else:
            outcomes['timeout'] += 1
    
    if verbose:
        print("=" * 70)
        print("RANDOM POLICY EVALUATION")
        print("=" * 70)
        print(f"Episodes: {n_episodes}\n")
        
        print("Outcomes:")
        for outcome in ['cure', 'death', 'timeout']:
            count = outcomes[outcome]
            pct = count / n_episodes * 100
            print(f"  {outcome.capitalize():10s}: {count:4d} ({pct:5.1f}%)")
        
        print(f"\nEpisode Statistics:")
        print(f"  Avg length:     {np.mean(stats['episode_length']):6.2f} days")
        print(f"  Avg resistance: {np.mean(stats['resistance']):6.1%}")
        
        print(f"\nAction Distribution:")
        total_actions = sum(stats['actions'].values())
        action_names = ['Wait', 'Narrow', 'Broad', 'Reserve']
        for action in range(4):
            count = stats['actions'][action]
            pct = count / total_actions * 100
            print(f"  {action_names[action]:8s}: {pct:5.1f}%")
        
    return outcomes, stats


def test_strategy(strategy_name, strategy_fn, n_episodes=500):
    """Test a specific strategy"""
    env = AntibioticResistanceEnv()
    outcomes = {'cure': 0, 'death': 0, 'timeout': 0}
    resistances = []
    lengths = []
    
    for _ in range(n_episodes):
        obs, _ = env.reset()
        done = False
        steps = 0
        
        while not done:
            action = strategy_fn(obs)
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
    
    cure_rate = outcomes['cure'] / n_episodes
    
    print(f"\n{strategy_name}:")
    print(f"  Cure rate:      {cure_rate*100:5.1f}%")
    print(f"  Death rate:     {outcomes['death']/n_episodes*100:5.1f}%")
    print(f"  Timeout rate:   {outcomes['timeout']/n_episodes*100:5.1f}%")
    print(f"  Avg resistance: {np.mean(resistances):6.1%}")
    print(f"  Avg length:     {np.mean(lengths):6.2f} days")
    
    return cure_rate, outcomes


def test_baseline_strategies():
    """Test several baseline strategies"""
    print("\n" + "=" * 70)
    print("BASELINE STRATEGY COMPARISON")
    print("=" * 70)
    
    strategies = {
        "Always Wait": lambda obs: 0,
        "Always Narrow": lambda obs: 1,
        "Always Broad": lambda obs: 2,
        "Always Reserve": lambda obs: 3,
        "Severity-based": lambda obs: 0 if obs[0] < 50 else (1 if obs[0] < 70 else 2),
    }
    
    results = {}
    for name, strategy in strategies.items():
        cure_rate, outcomes = test_strategy(name, strategy, n_episodes=500)
        results[name] = cure_rate
    
    print("\n" + "=" * 70)
    print("SUMMARY:")
    print("-" * 70)
    for name, cure_rate in sorted(results.items(), key=lambda x: x[1], reverse=True):
        print(f"{name:20s}: {cure_rate*100:5.1f}% cure rate")
    print("=" * 70)
    
    return results


def visualize_episode():
    """Show a single episode with detailed output"""
    print("\n" + "=" * 70)
    print("SAMPLE EPISODE WALKTHROUGH")
    print("=" * 70)
    
    env = AntibioticResistanceEnv()
    obs, _ = env.reset()
    
    action_names = ['Wait', 'Narrow', 'Broad', 'Reserve']
    
    print(f"\nInitial State:")
    env.render()
    
    done = False
    total_reward = 0
    
    while not done:
        # Random action for demonstration
        action = env.action_space.sample()
        obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        total_reward += reward
        
        print(f"  Action: {action_names[action]:8s} | Reward: {reward:7.2f}")
        env.render()
    
    outcome = "CURED" if obs[0] < 10 else ("DEATH" if obs[0] >= 100 else "TIMEOUT")
    print(f"\nEpisode Result: {outcome}")
    print(f"Total Reward: {total_reward:.2f}")
    print("=" * 70)


# === MAIN EXECUTION ===

if __name__ == "__main__":
    print("\n Testing Basic Antibiotic Environment\n")
    
    # Test 1: Random policy (main diagnostic)
    print("Test 1: Random Policy")
    print("-" * 70)
    outcomes, stats = test_random_policy(n_episodes=1000, verbose=True)
    
    # Test 2: Baseline strategies
    test_baseline_strategies()
    
    # Test 3: Sample episode
    visualize_episode()