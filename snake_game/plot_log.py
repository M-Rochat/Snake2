import pandas as pd
import matplotlib.pyplot as plt

# Load training log
log_path = 'logs/train_log.csv'
df = pd.read_csv(log_path)

# Plot mean reward, mean score, max score
plt.figure(figsize=(10, 6))
plt.plot(df['step'], df['mean_reward'], label='Mean Reward')
plt.plot(df['step'], df['mean_score'], label='Mean Score')
plt.plot(df['step'], df['max_score'], label='Max Score')
plt.xlabel('Step')
plt.ylabel('Score / Reward')
plt.title('Training Progress')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# Plot losses
plt.figure(figsize=(10, 6))
plt.plot(df['step'], df['policy_loss'], label='Policy Loss')
plt.plot(df['step'], df['value_loss'], label='Value Loss')
plt.xlabel('Step')
plt.ylabel('Loss')
plt.title('Losses During Training')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
