
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import EvalCallback
import os, sys

# Add project root to Python path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from environments.antibiotic_env import AntibioticResistanceEnv

os.makedirs('models/ddqn', exist_ok=True)
os.makedirs('logs/ddqn', exist_ok=True)

# === Environment initialisation ===
env = AntibioticResistanceEnv()       
# Separate environment prevents unstable training  
eval_env = AntibioticResistanceEnv()    

# === Evaluation Callback ===
# Periodically evaluate agent performance during training
# Saves best model based on mean evaluation reward
eval_callback = EvalCallback(
    eval_env,
    best_model_save_path='./models/ddqn/',
    log_path='./logs/ddqn/',
    eval_freq=1000,             # Evaluate every 1000 training steps
    n_eval_episodes=20,         # Average over 20 episodes per evaluation
    deterministic=True,
    verbose=1
)

# === Model Configuration ===
model = DQN(
    "MlpPolicy",                    # Network architecture 
    env,                            # Training environment
    learning_rate=5e-4,             # Learning parameter 
    buffer_size=50000,              # Experience replay buffer capacity
    learning_starts=1000,           # Steps of random exploration before training begins
    batch_size=128,                 # Minibatch size for gradient updates
    gamma=0.99,                     # Discount factor for future rewards
    target_update_interval=1000,    # Steps between target network updates
    exploration_fraction=0.6,       # Epsilon decays linearly for first 60% of training
    exploration_initial_eps=1.0,    # Start with 100% random actions
    tensorboard_log="./tensorboard_logs/",  # Enable logging for visualisations
    exploration_final_eps=0.05,     #Final epsilon (5% random actions)
    verbose=1,                      # Print training progress
    seed=42                         # Random seed for reproducibility
)

print("Training 60K steps on antibiotic treatment environment...")
# Train agent for 60K environment steps
model.learn(total_timesteps=60000, callback=eval_callback, progress_bar=True)
model.save("models/ddqn_final")
print("Done!")