import numpy as np

class Environment():
    def __init__(self):
        self.total_reward = 0
        self.state = 0
        self.truncated = False
        self.info = None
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
        self.info = None
        
        return (self.state, self.info)
        
    def step(self, action):
        (next_state, reward, done) = self.transitions[(self.state, action)]
        self.state = next_state
        self.total_reward += reward
        
        return (next_state, reward, done, self.truncated, self.info)


# Agent class for Training
class Agent():
    def __init__(self, q_table=np.zeros((3,2)), gamma=0.9, learning_rate=0.1, epsilon=0.5):
        self.q_table = q_table
        self.gamma = gamma
        self.learning_rate = learning_rate
        self.epsilon = epsilon
        
    def choose_actions(self, state):
        p = np.random.random()
        if p < self.epsilon:
            return np.random.choice(self.q_table.shape[1])
        else:
            return np.argmax(self.q_table[state])
        
    def update(self, state, action, reward, next_state, done):
        if done == False:
            self.q_table[state, action] = (
                (1-self.learning_rate) * self.q_table[state, action] 
                + self.learning_rate * (reward + self.gamma * np.max(self.q_table[next_state]))
            )
        else:
            self.q_table[state, action] = (
                (1-self.learning_rate) * self.q_table[state, action] + self.learning_rate * reward
            )


# Train main loop
def train(episodes, env, agent):
    for run in range(0, episodes):
        state, info = env.reset()
        done = False
        while done == False:
            action = agent.choose_actions(state)
            next_state, reward, done, truncated, info = env.step(action)
            agent.update(state, action, reward, next_state, done)
            state = next_state
    
        if run % 10000 == 0:
            print(f"第{run}个epochs")
            print(agent.q_table)


# Evaluate your Agent
def evaluate(env, agent):        
    state, info = env.reset()
    done = False
    agent.epsilon = 0

    while done == False:
        action = agent.choose_actions(state)
        next_state, reward, done, truncated, info = env.step(action)
        state = next_state

def main():
    env = Environment()
    agent = Agent()
    seed = 42
    episodes = 1500
    np.random.seed(seed)

    train(episodes, env, agent)
    evaluate(env, agent)
    
    
if __name__ == '__main__':
    main()