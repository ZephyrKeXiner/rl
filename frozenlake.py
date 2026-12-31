import gymnasium as gym
import numpy as np

from q_learning import Environment, Agent, train, evaluate

seed = 42
np.random.seed(seed)

env = gym.make("FrozenLake-v1")
observation, info = env.reset()

q_table = np.zeros((env.observation_space.n, env.action_space.n))
learning_rate = 0.2

agent = Agent(
    q_table=q_table,
    learning_rate=learning_rate
)

episodes = 100000
train(episodes, env, agent)

env = gym.make("FrozenLake-v1", render_mode='human')
evaluate(env, agent)