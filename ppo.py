import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt


# =====================
# Actor-Critic Networks
# =====================

class Actor(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.Tanh(),
            nn.Linear(64, action_dim),
            nn.Softmax(dim=-1)
        )

    def forward(self, x):
        return self.net(x)


class Critic(nn.Module):
    def __init__(self, state_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.net(x)


# =====================
# Helper Functions
# =====================

def compute_returns(rewards, gamma=0.99):
    returns = []
    G = 0
    for r in reversed(rewards):
        G = r + gamma * G
        returns.insert(0, G)
    return returns


def compute_advantages(returns, values):
    advantages = np.array(returns) - np.array(values)
    return advantages


# =====================
# PPO Training Function
# =====================

def train_ppo(clipped=True):

    env = gym.make("CartPole-v1")
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    actor = Actor(state_dim, action_dim)
    critic = Critic(state_dim)

    optimizer = optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=3e-4)

    eps_clip = 0.2
    gamma = 0.99

    max_episodes = 300
    rewards_history = []

    for episode in range(max_episodes):

        state, _ = env.reset()
        done = False

        states = []
        actions = []
        rewards = []
        log_probs = []
        values = []

        total_reward = 0

        # -------- Rollout --------
        while not done:
            state_tensor = torch.FloatTensor(state)

            probs = actor(state_tensor)
            dist = torch.distributions.Categorical(probs)

            action = dist.sample()
            log_prob = dist.log_prob(action)

            value = critic(state_tensor)

            next_state, reward, done, _, _ = env.step(action.item())

            states.append(state)
            actions.append(action.item())
            rewards.append(reward)
            log_probs.append(log_prob.detach())
            values.append(value.item())

            state = next_state
            total_reward += reward

        # -------- Compute Returns & Advantages --------
        returns = compute_returns(rewards, gamma)
        advantages = compute_advantages(returns, values)

        states = torch.FloatTensor(states)
        actions = torch.LongTensor(actions)
        old_log_probs = torch.stack(log_probs)
        returns = torch.FloatTensor(returns)
        advantages = torch.FloatTensor(advantages)

        # Normalize advantages (important)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # -------- PPO Update --------
        for _ in range(4):  # multiple epochs

            probs = actor(states)
            dist = torch.distributions.Categorical(probs)

            new_log_probs = dist.log_prob(actions)
            entropy = dist.entropy().mean()

            values_pred = critic(states).squeeze()

            ratio = torch.exp(new_log_probs - old_log_probs)

            if clipped:
                clipped_ratio = torch.clamp(ratio, 1 - eps_clip, 1 + eps_clip)
                policy_loss = -torch.min(ratio * advantages,
                                         clipped_ratio * advantages).mean()
            else:
                policy_loss = -(ratio * advantages).mean()

            value_loss = (returns - values_pred).pow(2).mean()

            loss = policy_loss + 0.5 * value_loss - 0.01 * entropy

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        rewards_history.append(total_reward)

        if episode % 10 == 0:
            print(f"Episode {episode}, Reward: {total_reward}")

    env.close()
    return rewards_history


# =====================
# Train Both Versions
# =====================

print("Training PPO (Clipped)...")
clipped_rewards = train_ppo(clipped=True)

print("Training PPO (Unclipped)...")
unclipped_rewards = train_ppo(clipped=False)


# =====================
# Plot Results
# =====================

plt.plot(clipped_rewards, label="Clipped PPO")
plt.plot(unclipped_rewards, label="Unclipped PPO")
plt.xlabel("Episodes")
plt.ylabel("Reward")
plt.legend()
plt.title("PPO Clipped vs Unclipped")
plt.show()


# =====================
# Render Final Agent
# =====================

env = gym.make("CartPole-v1", render_mode="human")

state, _ = env.reset()
done = False

actor = Actor(env.observation_space.shape[0], env.action_space.n)

# NOTE: In real case, load trained weights
# actor.load_state_dict(torch.load("ppo_actor.pth"))

while not done:
    state_tensor = torch.FloatTensor(state)
    probs = actor(state_tensor)
    action = torch.argmax(probs).item()

    state, _, done, _, _ = env.step(action)

env.close()