import pyautogui
import torch
import torch.nn as nn
import torch.optim as optim
import random
import time
from collections import deque
from config import *
from utils import get_state, calculate_reward

# --- Neural Network (DQN)
class DQN(nn.Module):
    def __init__(self):
        super(DQN, self).__init__()
        self.fc1 = nn.Linear(STATE_SIZE, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, ACTION_SIZE)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)

# --- Initialization
policy_net = DQN().to(DEVICE)
target_net = DQN().to(DEVICE)
target_net.load_state_dict(policy_net.state_dict())
optimizer = optim.Adam(policy_net.parameters(), lr=LEARNING_RATE)
replay_memory = deque(maxlen=REPLAY_MEMORY_SIZE)

# --- Training Loop
def train():
    epsilon = EPSILON_START
    for episode in range(EPISODES):
        state = get_state()
        state = torch.FloatTensor(state).unsqueeze(0).to(DEVICE)
        total_reward = 0

        for step in range(100):  # Steps per episode
            # Select action (ε-greedy)
            if random.random() < epsilon:
                action = random.choice(range(ACTION_SIZE))  # Random action
            else:
                with torch.no_grad():
                    action = policy_net(state).max(1)[1].item()

            # Execute action
            if action == 0:
                pyautogui.keyDown('w')  # Move forward
            elif action == 1:
                pyautogui.keyDown('s')  # Move backward
            elif action == 2:
                pyautogui.keyDown('a')  # Rotate left
            elif action == 3:
                pyautogui.keyDown('d')  # Rotate right
            time.sleep(0.1)
            pyautogui.keyUp('w'), pyautogui.keyUp('s'), pyautogui.keyUp('a'), pyautogui.keyUp('d')

            # Observe new state and reward
            next_state = get_state()
            reward = calculate_reward(next_state)
            total_reward += reward

            # Save experience to replay memory
            replay_memory.append((
                state,
                action,
                reward,
                torch.FloatTensor(next_state).unsqueeze(0).to(DEVICE)
            ))

            # Train the network
            if len(replay_memory) >= BATCH_SIZE:
                batch = random.sample(replay_memory, BATCH_SIZE)
                states, actions, rewards, next_states = zip(*batch)
                states = torch.cat(states)
                actions = torch.tensor(actions, device=DEVICE).unsqueeze(1)
                rewards = torch.tensor(rewards, device=DEVICE)
                next_states = torch.cat(next_states)

                # Compute Q-values
                current_q = policy_net(states).gather(1, actions)
                max_next_q = target_net(next_states).detach().max(1)[0]
                target_q = rewards + GAMMA * max_next_q

                # Update policy network
                loss = nn.MSELoss()(current_q.squeeze(), target_q)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            state = torch.FloatTensor(next_state).unsqueeze(0).to(DEVICE)

        # Update epsilon and target network
        epsilon = max(EPSILON_END, epsilon * EPSILON_DECAY)
        if episode % 10 == 0:
            target_net.load_state_dict(policy_net.state_dict())
            torch.save(policy_net.state_dict(), f"models/dqn_episode_{episode}.pth")

        print(f"Episode {episode}/{EPISODES}, Total Reward: {total_reward:.2f}, Epsilon: {epsilon:.2f}")

if __name__ == "__main__":
    train()

'''
import pyautogui
import torch
import torch.nn as nn
import torch.optim as optim
import random
import time
from collections import deque
from config import *
from utils import detect_flag, calculate_reward

# --- Neural Network (DQN) ---
class DQN(nn.Module):
    def __init__(self):
        super(DQN, self).__init__()
        self.fc1 = nn.Linear(STATE_SIZE, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, ACTION_SIZE)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)

# --- Initialization ---
policy_net = DQN().to(DEVICE)
target_net = DQN().to(DEVICE)
target_net.load_state_dict(policy_net.state_dict())
optimizer = optim.Adam(policy_net.parameters(), lr=LEARNING_RATE)
replay_memory = deque(maxlen=REPLAY_MEMORY_SIZE)

# --- Training Loop ---
def train():
    epsilon = EPSILON_START
    for episode in range(EPISODES):
        # Get initial state (prioritize red flag)
        state = detect_flag(FLAG_TEMPLATE_PATHS["red"])
        state = torch.FloatTensor(state).unsqueeze(0).to(DEVICE)
        total_reward = 0

        for step in range(100):  # Steps per episode
            # Select action (ε-greedy)
            if random.random() < epsilon:
                action = random.choice([0, 1, 2])  # Left, Right, Forward
            else:
                with torch.no_grad():
                    action = policy_net(state).max(1)[1].item()

            # Execute action
            if action == 0:
                pyautogui.keyDown('a')
                time.sleep(0.1)
                pyautogui.keyUp('a')
            elif action == 1:
                pyautogui.keyDown('d')
                time.sleep(0.1)
                pyautogui.keyUp('d')
            else:
                pyautogui.keyDown('w')
                time.sleep(0.1)
                pyautogui.keyUp('w')

            # Observe new state and reward
            next_state = detect_flag(FLAG_TEMPLATE_PATHS["red"])
            reward = calculate_reward(next_state)
            total_reward += reward

            # Save experience to replay memory
            replay_memory.append((
                state,
                action,
                reward,
                torch.FloatTensor(next_state).unsqueeze(0).to(DEVICE)
            ))

            # Train the network
            if len(replay_memory) >= BATCH_SIZE:
                batch = random.sample(replay_memory, BATCH_SIZE)
                states, actions, rewards, next_states = zip(*batch)
                states = torch.cat(states)
                actions = torch.tensor(actions, device=DEVICE).unsqueeze(1)
                rewards = torch.tensor(rewards, device=DEVICE)
                next_states = torch.cat(next_states)

                # Compute Q-values
                current_q = policy_net(states).gather(1, actions)
                max_next_q = target_net(next_states).detach().max(1)[0]
                target_q = rewards + GAMMA * max_next_q

                # Update policy network
                loss = nn.MSELoss()(current_q.squeeze(), target_q)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            state = torch.FloatTensor(next_state).unsqueeze(0).to(DEVICE)

        # Update epsilon and target network
        epsilon = max(EPSILON_END, epsilon * EPSILON_DECAY)
        if episode % 10 == 0:
            target_net.load_state_dict(policy_net.state_dict())
            torch.save(policy_net.state_dict(), f"models/dqn_episode_{episode}.pth")

        print(f"Episode {episode}/{EPISODES}, Reward: {total_reward}, Epsilon: {epsilon:.2f}")

if __name__ == "__main__":
    train()

'''