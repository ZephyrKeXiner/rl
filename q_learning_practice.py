import numpy as np

class Environment():
    def __init__(self):
        self.total_reward = 0
        self.state = 0
        # transitions: (state, action): (next_state, reward, done)
        self.transitions = {
            (0, 0): (2, 3, True),
            (0, 1): (1, -1, False),
            (1, 0): (2, 10, True),
            (1, 1): (2, -4, True)
        }
        
    def reset(self):
        self.total_reward = 0
        self.state = 0
        
        return self.state
        
    def step(self, action):
        (next_state, reward, done) = self.transitions[(self.state, action)]
        self.state = next_state
        self.total_reward += reward
        
        return (next_state, reward, done)
    
class Agent():
    def __init__(self):
        self.q_table = np.zeros((3,2))
        self.gamma = 0.9
        self.learning_rate = 0.1
        self.epsilon = 0.5
        
    def choose_actions(self):
        p = np.random.randn()
        if p < self.epsilon:
            return np.random.choice(2)
        else:
            return np.argmax(np.mean(self.q_table, axis=0))
        
    def update(self, state, action, reward, next_state, done):
        if done == False:
            self.q_table[state, action] = (1-self.learning_rate) * self.q_table[state, action] 
            + self.learning_rate * (reward + self.gamma * np.argmax(self.q_table[next_state]))
        else:
            self.q_table[state, action] = (1-self.learning_rate) * self.q_table[state, action] 
            + self.learning_rate * reward            
        
env = Environment()
agent = Agent()

seed = 42
episodes = 100000

for i in range(0, episodes):
    state = env.reset()
    done = False
    while done == False:
        action = agent.choose_actions()
        next_state, reward, done = env.step(action)
        agent.update(state, action, reward, next_state, done)
        state = next_state
    
    if i % 100 == 0:
        print(agent.q_table)
        
    