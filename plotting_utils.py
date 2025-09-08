import matplotlib.pyplot as plt
import numpy as np


def plot_training_stats(rewards, steps, success_rates, window=10, name="training_stats"):
    """
    Plot training statistics in a single figure with multiple subplots.
    """
    plt.figure(figsize=(20, 5))
    
    # Convert to numpy arrays and ensure they're 1D
    rewards = np.array(rewards).flatten()
    steps = np.array(steps).flatten()
    success_rates = np.array(success_rates).flatten() if len(success_rates) > 0 else np.array([])
    
    # Plot rewards
    plt.subplot(1, 4, 1)
    if len(rewards) > 0:
        plt.plot(rewards, alpha=0.5)
        
        # Plot moving average for rewards
        # if len(rewards) >= window:
        #     moving_avg = np.convolve(rewards, np.ones(window)/window, mode='valid')
        #     plt.plot(np.arange(window-1, window-1+len(moving_avg)), moving_avg)
    
    plt.title('Rewards per Episode')
    plt.xlabel('Episode')
    plt.ylabel('Total Reward')
    
    # Plot steps
    plt.subplot(1, 4, 2)
    if len(steps) > 0:
        plt.plot(steps, alpha=0.5)
        
        # if len(steps) >= window:
        #     moving_avg = np.convolve(steps, np.ones(window)/window, mode='valid')
        #     plt.plot(np.arange(window-1, window-1+len(moving_avg)), moving_avg)
    
    plt.title('Steps per Episode')
    plt.xlabel('Episode')
    plt.ylabel('Steps')
    
    # Plot success rate
    plt.subplot(1, 4, 3)
    if len(success_rates) > 0 and len(success_rates) >= window:
        plt.plot(success_rates, alpha=0.5)
        moving_avg = np.convolve(success_rates, np.ones(window)/window, mode='valid')
        plt.plot(np.arange(window-1, window-1+len(moving_avg)), moving_avg)
    elif len(success_rates) > 0:
        plt.plot(success_rates, alpha=0.5)
    else:
        plt.text(0.5, 0.5, 'No success rate data', ha='center', va='center', transform=plt.gca().transAxes)
    
    plt.title('Success Rate')
    plt.xlabel('Episode')
    plt.ylabel('Success Rate')
    plt.ylim([-0.05, 1.05])  # Set y-axis limits for percentage display
    
    # Plot average success rate
    plt.subplot(1, 4, 4)
    if len(success_rates) > 0:
        avg_success_rate = sum(success_rates) / len(success_rates)
        plt.bar(['Average Success Rate'], [avg_success_rate], color='green', alpha=0.7)
        plt.text(0, avg_success_rate + 0.05, f'{avg_success_rate:.3f}', ha='center', va='bottom', fontweight='bold')
        plt.ylim([0, 1.1])
        plt.ylabel('Success Rate')
        plt.title(f'Average Success Rate\n({avg_success_rate:.1%})')
    else:
        plt.text(0.5, 0.5, 'No success rate data', ha='center', va='center', transform=plt.gca().transAxes)
        plt.title('Average Success Rate')
    
    plt.tight_layout()  # Adjust spacing between subplots
    plt.savefig(f'{name}.png')
    plt.close()
    print("Training statistics visualization created successfully!")


def plot_cum_reward_over_time(stats, name="avg_cum_reward_over_time"):
    """
    Plot cumulative rewards over time.
    """
    plt.figure(figsize=(10, 6))
    plt.plot(stats['cum_rewards'])
    plt.title('Cumulative Reward Over Time')
    plt.xlabel('Episode')
    plt.ylabel('Cumulative Reward')
    plt.grid(True, alpha=0.3)
    plt.savefig(f'{name}.png')
    plt.close()
    print(f"Cumulative reward plot saved as {name}.png")


def plot_learning_curve_separate(learning_curve, model_name):
    """
    Create three separate plots for avg_cum_rewards, avg_steps, and avg_success_rate.
    """

    plt.figure(figsize=(20, 5))

    # Plot 1: Average Cumulative Rewards

    plt.subplot(1, 3, 1)
    plt.plot(learning_curve['avg_cum_rewards'], 'b-', linewidth=2, marker='o', markersize=4)
    plt.title(f'Average Cumulative Rewards Over Time - {model_name}')
    plt.xlabel('Training Iteration')
    plt.ylabel('Average Cumulative Reward')
    plt.grid(True, alpha=0.3)
    
    # Plot 2: Average Steps
    plt.subplot(1, 3, 2)
    plt.plot(learning_curve['avg_steps'], 'g-', linewidth=2, marker='s', markersize=4)
    plt.title(f'Average Steps per Episode Over Time - {model_name}')
    plt.xlabel('Training Iteration')
    plt.ylabel('Average Steps per Episode')
    plt.grid(True, alpha=0.3)
    
    # Plot 3: Average Success Rate
    plt.subplot(1, 3, 3)
    plt.plot(learning_curve['avg_success_rate'], 'r-', linewidth=2, marker='^', markersize=4)
    plt.title(f'Average Success Rate Over Time - {model_name}')
    plt.xlabel('Training Iteration')
    plt.ylabel('Average Success Rate')
    plt.ylim([0, 1.05])  # Set y-axis limits for percentage display
    plt.grid(True, alpha=0.3)
    plt.tight_layout()  # Adjust spacing between subplots
    plt.savefig(f'{model_name}_stats_separate.png', dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Three separate learning curve plots saved for {model_name}")


def plot_learning_curve_combined(learning_curve, model_name):
    """
    Plot all three metrics in a single figure with subplots (original combined version).
    """
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5))
    
    # Plot 1: Average Cumulative Rewards
    ax1.plot(learning_curve['avg_cum_rewards'], 'b-', linewidth=2, marker='o', markersize=4)
    ax1.set_title('Average Cumulative Rewards')
    ax1.set_xlabel('Training Iteration')
    ax1.set_ylabel('Average Cumulative Reward')
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Average Steps
    ax2.plot(learning_curve['avg_steps'], 'g-', linewidth=2, marker='s', markersize=4)
    ax2.set_title('Average Steps per Episode')
    ax2.set_xlabel('Training Iteration')
    ax2.set_ylabel('Average Steps per Episode')
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Average Success Rate
    ax3.plot(learning_curve['avg_success_rate'], 'r-', linewidth=2, marker='^', markersize=4)
    ax3.set_title('Average Success Rate')
    ax3.set_xlabel('Training Iteration')
    ax3.set_ylabel('Average Success Rate')
    ax3.set_ylim([0, 1.05])
    ax3.grid(True, alpha=0.3)
    
    plt.suptitle(f'Learning Curves - {model_name}', fontsize=16)
    plt.tight_layout()
    plt.savefig(f'{model_name}_learning_curves_combined.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Combined learning curve plot saved for {model_name}")
