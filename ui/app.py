from flask import Flask, render_template, request, jsonify
import sys
import os
sys.path.append('../src')

import torch
import numpy as np
from dqn_agent import DQNAgent
from cartpole_env import CartPoleEnvironment
import base64
from io import BytesIO
import matplotlib.pyplot as plt

app = Flask(__name__)

class RLWebInterface:
    def __init__(self):
        self.env = None
        self.agent = None
        self.current_state = None
        self.total_reward = 0
        self.step_count = 0
        
    def initialize_environment(self):
        self.env = CartPoleEnvironment()
        self.agent = DQNAgent(self.env.state_size, self.env.action_size)
        # Load pre-trained model
        try:
            self.agent.load("../models/cartpole_dqn_final.pth")
            self.agent.epsilon = 0.01
            print("✅ Pre-trained model loaded in UI")
        except:
            print("❌ No pre-trained model found. Using random weights.")
        
    def reset_environment(self):
        if self.env:
            state = self.env.reset()
            if isinstance(state, tuple):
                state = state[0]
            self.current_state = np.reshape(state, [1, self.env.state_size])
            self.total_reward = 0
            self.step_count = 0
            return self.get_state_info()
        return None
    
    def step_environment(self, action=None):
        if self.env and self.current_state is not None:
            if action is None:
                action = self.agent.act(self.current_state)
            
            result = self.env.step(action)
            next_state, reward, done, info = result[0], result[1], result[2], result[3]
            
            next_state = np.reshape(next_state, [1, self.env.state_size])
            self.current_state = next_state
            self.total_reward += reward
            self.step_count += 1
            
            return {
                'state': self.current_state[0].tolist(),
                'reward': float(reward),
                'total_reward': float(self.total_reward),
                'step': self.step_count,
                'done': bool(done),
                'action': int(action)
            }
        return None
    
    def get_state_info(self):
        if self.current_state is not None:
            state_tensor = torch.FloatTensor(self.current_state[0]).unsqueeze(0)
            q_values = self.agent.model(state_tensor).detach().numpy()[0]
            
            return {
                'state': self.current_state[0].tolist(),
                'q_values': q_values.tolist(),
                'recommended_action': int(np.argmax(q_values))
            }
        return None
    
    def create_plot(self):
        """Create a sample performance plot"""
        plt.figure(figsize=(8, 4))
        
        # Sample data - in real scenario, use actual training data
        episodes = list(range(1, 101))
        scores = [min(500, 10 + i * 5) for i in range(100)]
        
        plt.plot(episodes, scores, 'b-', alpha=0.7, linewidth=2)
        plt.fill_between(episodes, scores, alpha=0.3)
        plt.title('DQN Agent Performance on CartPole')
        plt.xlabel('Training Episode')
        plt.ylabel('Average Score')
        plt.grid(True, alpha=0.3)
        plt.axhline(y=195, color='r', linestyle='--', label='Solved (195)')
        plt.legend()
        
        # Save plot to bytes
        buffer = BytesIO()
        plt.savefig(buffer, format='png', dpi=150, bbox_inches='tight')
        buffer.seek(0)
        plot_data = base64.b64encode(buffer.getvalue()).decode()
        plt.close()
        
        return f"data:image/png;base64,{plot_data}"

rl_interface = RLWebInterface()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/init', methods=['POST'])
def initialize():
    rl_interface.initialize_environment()
    state_info = rl_interface.reset_environment()
    plot_data = rl_interface.create_plot()
    
    return jsonify({
        'status': 'success',
        'state_info': state_info,
        'plot': plot_data
    })

@app.route('/reset', methods=['POST'])
def reset():
    state_info = rl_interface.reset_environment()
    return jsonify({
        'status': 'success',
        'state_info': state_info
    })

@app.route('/step', methods=['POST'])
def step():
    data = request.get_json()
    action = data.get('action')
    
    result = rl_interface.step_environment(action)
    state_info = rl_interface.get_state_info()
    
    return jsonify({
        'status': 'success',
        'step_result': result,
        'state_info': state_info
    })

@app.route('/state', methods=['GET'])
def get_state():
    state_info = rl_interface.get_state_info()
    return jsonify({
        'status': 'success',
        'state_info': state_info
    })

if __name__ == '__main__':
    # Create models directory if it doesn't exist
    os.makedirs('../models', exist_ok=True)
    print("🚀 Starting Flask server on http://localhost:5000")
    app.run(debug=True, port=5000)