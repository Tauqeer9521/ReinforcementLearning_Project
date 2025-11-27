import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from dqn_agent import DQNAgent
from cartpole_env import CartPoleEnvironment
import matplotlib.pyplot as plt
import numpy as np

def train_agent(episodes=500, batch_size=32):
    env = CartPoleEnvironment()
    agent = DQNAgent(env.state_size, env.action_size)
    
    scores = []
    
    for e in range(episodes):
        state = env.reset()
        # Remove the reshape - use state as is
        state = state.reshape(1, -1)
        
        score = 0
        for time in range(500):
            action = agent.act(state)
            next_state, reward, done, info = env.step(action)
            
            # Simple reward
            reward = reward if not done else -10
            
            next_state = next_state.reshape(1, -1)
            agent.remember(state, action, reward, next_state, done)
            state = next_state
            score += reward
            
            if done:
                scores.append(time + 1)
                if (e + 1) % 10 == 0:
                    print(f"Episode: {e+1}/{episodes}, Score: {time+1}, Epsilon: {agent.epsilon:.3f}")
                break
                
            if len(agent.memory) > batch_size:
                agent.replay(batch_size)
                
        # Save model every 100 episodes
        if (e + 1) % 100 == 0:
            agent.save(f"../models/cartpole_dqn_{e+1}.pth")
            
    env.close()
    
    # Plot results
    plt.figure(figsize=(12, 6))
    plt.plot(scores)
    plt.title('DQN Training Progress - CartPole')
    plt.xlabel('Episode')
    plt.ylabel('Score')
    plt.grid(True)
    
    # Add moving average
    if len(scores) >= 10:
        window = 10
        weights = np.ones(window) / window
        moving_avg = np.convolve(scores, weights, 'valid')
        plt.plot(range(window-1, len(scores)), moving_avg, 'r-', linewidth=2, label='Moving Average')
        plt.legend()
    
    plt.savefig('../models/training_progress.png')
    plt.show()
    
    return agent, scores

if __name__ == "__main__":
    # Create models directory if it doesn't exist
    os.makedirs('../models', exist_ok=True)
    
    print("🚀 Starting DQN Training for CartPole...")
    print("This will take about 10-15 minutes...")
    print("Training progress will be shown every 10 episodes...")
    
    try:
        agent, scores = train_agent(episodes=500, batch_size=32)
        agent.save("../models/cartpole_dqn_final.pth")
        
        # Calculate average of last 100 episodes
        if len(scores) >= 100:
            avg_score = np.mean(scores[-100:])
        else:
            avg_score = np.mean(scores)
            
        print(f"✅ Training completed!")
        print(f"📊 Final average score: {avg_score:.2f}")
        print(f"🎯 Best score: {max(scores)}")
        print("💾 Model saved as 'cartpole_dqn_final.pth'")
        
        if avg_score >= 195:
            print("🎉 CONGRATULATIONS! Your agent solved CartPole!")
        elif avg_score >= 100:
            print("💪 Great progress! Your agent is learning well!")
        else:
            print("🔧 Agent is still learning. Consider more training episodes.")
            
    except Exception as e:
        print(f"❌ Error during training: {str(e)}")
        import traceback
        traceback.print_exc()