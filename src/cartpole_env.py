import gymnasium as gym
import numpy as np

class CartPoleEnvironment:
    def __init__(self):
        self.env = gym.make('CartPole-v1')
        self.state_size = self.env.observation_space.shape[0]
        self.action_size = self.env.action_space.n
        
    def reset(self):
        state, info = self.env.reset()
        return state
        
    def step(self, action):
        state, reward, terminated, truncated, info = self.env.step(action)
        done = terminated or truncated
        return state, reward, done, info
        
    def render(self):
        return self.env.render()
        
    def close(self):
        self.env.close()
        
    def get_random_state(self):
        return self.env.observation_space.sample()