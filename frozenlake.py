import gymnasium as gym
import numpy as np

from gymnasium.envs.toy_text.frozen_lake import generate_random_map

from q_learning import Environment, Agent, train, evaluate

seed = 42
np.random.seed(seed)

env = gym.make(
    "FrozenLake-v1",
    is_slippery=False,
    desc=generate_random_map(
        size=4, seed=seed
    )
)
observation, info = env.reset()

q_table = np.zeros((env.observation_space.n, env.action_space.n))
learning_rate = 0.2

agent = Agent(
    q_table=q_table,
    learning_rate=learning_rate
)

episodes = 4000
train(episodes, env, agent)

env = gym.make("FrozenLake-v1",
               is_slippery=False, 
               render_mode='human',
               desc=generate_random_map(
                   size=4, seed=seed
                ))
evaluate(env, agent)