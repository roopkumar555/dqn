# main.py

import gym
import numpy as np
import pandas as pd
import yfinance as yf
import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque
import matplotlib
matplotlib.use('Agg') # Use a non-interactive backend for saving the figure
import matplotlib.pyplot as plt

# --- Environment Class ---
class TradingEnv(gym.Env):
    def __init__(self, data, initial_balance=10000):
        super(TradingEnv, self).__init__()
        self.data = data.to_numpy()
        self.n_steps = len(self.data)
        self.current_step = 0
        self.initial_balance = initial_balance
        self.balance = initial_balance
        self.positions = np.zeros(data.shape[1]) # Number of tickers
        self.action_space = gym.spaces.Discrete(3) # Hold, Buy, Sell
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(data.shape[1] + 1,), dtype=np.float32
        )

    def reset(self):
        self.current_step = 0
        self.balance = self.initial_balance
        self.positions = np.zeros(self.data.shape[1])
        return self._get_obs()

    def _get_obs(self):
        prices = self.data[self.current_step, :]
        obs = np.append(prices, self.balance)
        return obs

    def step(self, action):
        prices = self.data[self.current_step, :]
        done = False

        # Apply action to all stocks for simplicity
        # This logic can be improved to act on individual stocks
        for i in range(len(self.positions)):
            if action == 1:  # Buy
                if self.balance >= prices[i]:
                    self.positions[i] += 1
                    self.balance -= prices[i]
            elif action == 2:  # Sell
                if self.positions[i] > 0:
                    self.positions[i] -= 1
                    self.balance += prices[i]

        self.current_step += 1
        if self.current_step >= self.n_steps - 1:
            done = True

        portfolio_value = self.balance + np.sum(self.positions * prices)
        reward = portfolio_value - self.initial_balance
        obs = self._get_obs()
        return obs, reward, done, {}

# --- DQN Neural Network Class ---
class DQN(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(DQN, self).__init__()
        self.fc1 = nn.Linear(input_dim, 128)
        self.fc2 = nn.Linear(128, 128)
        self.out = nn.Linear(128, output_dim)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.out(x)

# --- Main Training Function ---
def run_training():
    print("--- Starting Stock Data Download ---")
    tickers = ['AAPL', 'MSFT', 'GOOG']
    df = yf.download(tickers, start='2008-01-01', end='2009-12-31')
    data = df['Close']
    data = data.ffill().bfill() # Forward-fill then back-fill to handle NaNs
    print("--- Stock Data Download Complete ---")
    print(data.head())

    env = TradingEnv(data)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    q_net = DQN(state_dim, action_dim)
    target_net = DQN(state_dim, action_dim)
    target_net.load_state_dict(q_net.state_dict())

    optimizer = optim.Adam(q_net.parameters(), lr=0.001)
    criterion = nn.MSELoss()

    replay_buffer = deque(maxlen=2000)
    gamma = 0.95
    epsilon = 1.0
    epsilon_decay = 0.995
    epsilon_min = 0.01

    portfolio_values = []
    num_episodes = 50
    batch_size = 32

    print("\n--- Starting DQN Training ---")
    for episode in range(num_episodes):
        state = env.reset()
        total_reward = 0
        done = False
        while not done:
            if np.random.rand() < epsilon:
                action = env.action_space.sample()
            else:
                with torch.no_grad():
                    state_tensor = torch.FloatTensor(state).unsqueeze(0)
                    q_values = q_net(state_tensor)
                    action = torch.argmax(q_values).item()

            next_state, reward, done, _ = env.step(action)
            replay_buffer.append((state, action, reward, next_state, done))
            state = next_state
            total_reward += reward

            if len(replay_buffer) >= batch_size:
                minibatch = random.sample(replay_buffer, batch_size)
                for s, a, r, s_next, d in minibatch:
                    s_tensor = torch.FloatTensor(s)
                    s_next_tensor = torch.FloatTensor(s_next)
                    
                    target = r
                    if not d:
                        target = r + gamma * torch.max(target_net(s_next_tensor)).item()

                    q_values = q_net(s_tensor)
                    target_q = q_values.clone()
                    target_q[a] = target
                    
                    optimizer.zero_grad()
                    loss = criterion(q_values, target_q)
                    loss.backward()
                    optimizer.step()

        # Epsilon decay
        if epsilon > epsilon_min:
            epsilon *= epsilon_decay

        # Update target network
        if episode % 10 == 0:
            target_net.load_state_dict(q_net.state_dict())

        # Log portfolio value at the end of the episode
        final_portfolio_value = env.balance + np.sum(env.positions * env.data[env.current_step])
        portfolio_values.append(final_portfolio_value)
        print(f"Episode {episode + 1}: Total Reward = {total_reward:.2f}, Final Portfolio Value = {final_portfolio_value:.2f}")

    print("--- Training Complete ---")

    # --- Plotting and Saving the Figure ---
    print("--- Generating and Saving Plot ---")
    plt.figure(figsize=(10, 6))
    plt.plot(portfolio_values)
    plt.title("Portfolio Value Over Episodes")
    plt.xlabel("Episode")
    plt.ylabel("Portfolio Value ($)")
    plt.grid(True)
    plt.savefig("portfolio_value.png")
    print("--- Plot saved to portfolio_value.png ---")

if __name__ == "__main__":
    run_training()