from stable_baselines3 import DQN
import inspect
import os, sys
import torch
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from environments.antibiotic_env import AntibioticResistanceEnv
env = AntibioticResistanceEnv()
model = DQN("MlpPolicy", env, verbose=0)

"""
Definitive test: Modify online network and check if target changes
If they share weights, both will change. If separate, only online changes.
"""

print("="*70)
print("DEFINITIVE DOUBLE DQN TEST")
print("="*70)

env = AntibioticResistanceEnv()
model = DQN("MlpPolicy", env, verbose=0, learning_starts=0)

# Get first weight from each network
online_params = list(model.q_net.parameters())
target_params = list(model.q_net_target.parameters())

print("\nBEFORE MODIFICATION:")
print(f"Online first weight: {online_params[0][0,0].item():.8f}")
print(f"Target first weight: {target_params[0][0,0].item():.8f}")

# Store original target value
original_target = target_params[0][0,0].item()

print("\nMODIFYING ONLINE NETWORK...")
# Modify online network weights
with torch.no_grad():
    online_params[0][0,0] += 999.0  # Add huge value to make change obvious

print("\nAFTER MODIFYING ONLINE:")
print(f"Online first weight: {online_params[0][0,0].item():.8f}")
print(f"Target first weight: {target_params[0][0,0].item():.8f}")

# Check if target changed
target_changed = abs(target_params[0][0,0].item() - original_target) > 0.001

print("\n" + "="*70)
print("RESULT:")
print("="*70)

if target_changed:
    print(" TARGET NETWORK CHANGED")
    print("  They SHARE THE SAME WEIGHTS")
    print("  This is STANDARD DQN, not Double DQN")

else:
    print(" TARGET NETWORK DID NOT CHANGE")
    print("  They have SEPARATE WEIGHTS")
    print("  This IS Double DQN")


print("="*70)

# Additional check: Are they the same object?
print("\nADDITIONAL CHECKS:")
print(f"Same object? {model.q_net is model.q_net_target}")
print(f"Same data pointer? {online_params[0].data_ptr() == target_params[0].data_ptr()}")