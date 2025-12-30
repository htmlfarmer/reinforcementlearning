import numpy as np
import random

# Grid-world size
n_states = 16  # 4x4 grid
actions = [0,1,2,3]  # 0=up,1=down,2=left,3=right

# Q-table
Q = np.zeros((n_states, len(actions)))

# Parameters
alpha = 0.1   # learning rate
gamma = 0.9   # discount factor
epsilon = 0.2 # exploration probability
n_episodes = 1000

# Simple function to get next state
def next_state(s, a):
    if a == 0: s = max(s-4,0)
    if a == 1: s = min(s+4,15)
    if a == 2: s = s-1 if s%4!=0 else s
    if a == 3: s = s+1 if s%4!=3 else s
    return s

# Reward function
def reward(s):
    return 1 if s == 15 else 0  # goal at bottom-right

# Q-learning loop
for episode in range(n_episodes):
    state = 0  # start at top-left
    while state != 15:
        if random.random() < epsilon:
            action = random.choice(actions)  # explore
        else:
            action = np.argmax(Q[state])     # exploit

        s_next = next_state(state, action)
        r = reward(s_next)

        # Q-learning update
        Q[state, action] += alpha * (r + gamma * np.max(Q[s_next]) - Q[state, action])
        state = s_next

# Print learned Q-table
print(Q)
