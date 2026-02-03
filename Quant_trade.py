import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf



import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# Hyperparameters
T = 40          # Time periods (life-cycle)
gamma = 0.95    # Discount factor
r = 0.02        # Interest rate
lr = 0.01       # Learning rate for neural network
n_episodes = 5000  # Number of training episodes

# Utility function
def utility(c):
    return np.log(c)  # CRRA utility with sigma=1 (log utility)

# Neural Network Policy (Approximating c(a, z))
class PolicyNN(nn.Module):
    def __init__(self):
        super(PolicyNN, self).__init__()
        self.fc1 = nn.Linear(2, 32)
        self.fc2 = nn.Linear(32, 32)
        self.fc3 = nn.Linear(32, 1)  # Output: consumption choice

    def forward(self, state):
        x = torch.relu(self.fc1(state))
        x = torch.relu(self.fc2(x))
        x = torch.sigmoid(self.fc3(x))  # Normalized to [0,1] fraction of wealth
        return x

# Policy Optimization
policy = PolicyNN()
optimizer = optim.Adam(policy.parameters(), lr=lr)

# Training loop using policy gradient
for episode in range(n_episodes):
    a = np.random.uniform(1, 10)  # Initial asset
    z = np.random.uniform(0.5, 1.5)  # Random income shock
    total_reward = 0
    log_probs = []

    for t in range(T):
        state = torch.tensor([a, z], dtype=torch.float32)
        c_fraction = policy(state)  # Output: fraction of wealth to consume
        c = c_fraction.item() * (a + z)  # Actual consumption
        c = max(1e-4, c)  # Ensure positive consumption

        # Compute reward (utility)
        reward = utility(c)

        # Store log probability for policy gradient update
        log_prob = torch.log(c_fraction)
        log_probs.append(log_prob)

        # Transition to next state
        a = (1 + r) * (a + z - c)  # Update assets
        z = np.random.uniform(0.5, 1.5)  # New income shock

        total_reward += (gamma ** t) * reward  # Discounted reward

    # Compute policy gradient update
    loss = -sum(log_probs) * total_reward  # Reinforce loss
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # Print progress
    if episode % 500 == 0:
        print(f"Episode {episode}, Reward: {total_reward:.2f}")

# Test: Simulate the learned policy
print("\nTesting learned policy:")
a, z = 5, 1
for t in range(T):
    state = torch.tensor([a, z], dtype=torch.float32)
    c = policy(state).item() * (a + z)
    print(f"Period {t+1}: Assets = {a:.2f}, Income = {z:.2f}, Consumption = {c:.2f}")
    a = (1 + r) * (a + z - c)
    z = np.random.uniform(0.5, 1.5)  # New shock
