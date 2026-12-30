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
    
env = Environment()

print(env.step(1))
print(env.step(0))
print(env.total_reward)
env.reset()
print(env.step(1))
print(env.step(1))
print(env.total_reward)
env.reset()
print(env.step(0))
print(env.total_reward)
