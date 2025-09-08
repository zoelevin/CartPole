# Copyright 1996-2024 Cyberbotics Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import matplotlib.pyplot as plt
import numpy as np
import gymnasium as gym
from gymnasium import Wrapper
from plotting_utils import plot_training_stats, plot_cum_reward_over_time, plot_learning_curve_separate, plot_learning_curve_combined
import sys
import os
from stable_baselines3 import A2C, PPO
from stable_baselines3.common.evaluation import evaluate_policy

# Get the absolute path of the directory where the current script is located
current_dir = os.path.dirname(os.path.abspath(__file__))

# Get the path of the parent directory
parent_dir = os.path.dirname(current_dir)

# Get the path of the grandparent directory (two levels up)
grandparent_dir = os.path.dirname(parent_dir)
gggp_dir = os.path.dirname(grandparent_dir)

# Add the grandparent directory to the sys.path
sys.path.append(gggp_dir)



class CustomRewardWrapper(Wrapper):
    """
    Custom reward wrapper for CartPole environment.
    """
    def __init__(self, env, reward_type="balanced"):
        super().__init__(env)
        self.reward_type = reward_type
        self.prev_pole_angle = 0
        self.prev_cart_position = 0
        
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        
        # Extract state variables
        cart_position, cart_velocity, pole_angle, pole_angular_velocity = obs
        
        # Custom reward calculation based on reward_type
        if self.reward_type == "balanced":
            # Reward for keeping pole upright and cart centered
            angle_reward = 1.0 - abs(pole_angle) / 0.2095  # Max angle ~12 degrees
            position_reward = 1.0 - abs(cart_position) / 2.4  # Max position
            velocity_penalty = -0.1 * abs(cart_velocity)  # Penalize high velocity
            angular_velocity_penalty = -0.1 * abs(pole_angular_velocity)
            
            custom_reward = angle_reward + position_reward + velocity_penalty + angular_velocity_penalty
            
        elif self.reward_type == "stability":
            # Focus on stability - reward small changes
            angle_change = abs(pole_angle - self.prev_pole_angle)
            position_change = abs(cart_position - self.prev_cart_position)
            
            stability_reward = 2.0 - (angle_change * 10 + position_change * 5)
            custom_reward = max(stability_reward, 0.1)  # Minimum reward
            
        elif self.reward_type == "distance_based":
            # Reward based on distance from ideal state (upright, centered)
            distance_from_ideal = abs(pole_angle) + abs(cart_position) * 0.5
            custom_reward = 2.0 - distance_from_ideal * 5
            
        elif self.reward_type == "shaped":
            # Dense reward shaping
            if not terminated:
                # Base survival reward
                survival_reward = 1.0
                
                # Bonus for being upright
                upright_bonus = (0.2095 - abs(pole_angle)) / 0.2095
                
                # Bonus for being centered
                centered_bonus = (2.4 - abs(cart_position)) / 2.4
                
                # Small penalty for high velocities (encourage smooth control)
                velocity_penalty = -0.01 * (abs(cart_velocity) + abs(pole_angular_velocity))
                
                custom_reward = survival_reward + upright_bonus + centered_bonus + velocity_penalty
            else:
                # Large penalty for failure
                custom_reward = -10.0
                
        else:  # default/original
            custom_reward = reward
            
        # Update previous state for next step
        self.prev_pole_angle = pole_angle
        self.prev_cart_position = cart_position
        
        return obs, custom_reward, terminated, truncated, info
    
    def reset(self, **kwargs):
        self.prev_pole_angle = 0
        self.prev_cart_position = 0
        return self.env.reset(**kwargs)

    



def evaluate_training(model, n_eval_episodes=100, deterministic=True, render=True):
    #evaluate model over n episodes
    rewards_per_episode = []
    steps_per_episode = []
    success_rates = []
    total_steps=0
    total_reward = 0
    vec_env = model.get_env()
    obs = vec_env.reset()
    done = False
    i = 0
    for i in range(n_eval_episodes):
        while not done:
            action, _state = model.predict(obs, deterministic=True)
            obs, reward, done, info = vec_env.step(action)
            total_reward = total_reward + reward
            total_steps+=1
            #vec_env.render("human")
            # VecEnv resets automatically
            if done:
                obs = vec_env.reset()
                rewards_per_episode.append(total_reward)
                steps_per_episode.append(total_steps)
                # Consider it a success if the episode lasted more than 195 steps (CartPole-v1 threshold)
                success_rates.append(1 if total_steps >= 195 else 0)
                done = False
                total_reward = 0
                total_steps = 0
                i += 1
                break
        
    stats = {
    'cum_rewards': rewards_per_episode,
    'avg_cum_rewards': sum(rewards_per_episode)/len(rewards_per_episode),
    'steps': steps_per_episode,
    'avg_steps': sum(steps_per_episode)/len(steps_per_episode),
    'success_rates': success_rates,
    'avg_success_rate' : sum(success_rates)/len(success_rates)
    }
    return stats


def learning_curve(model, train_steps, evaluation_steps, plot_length):
    learning_curve = {
        'avg_cum_rewards': [],
        'avg_steps': [],
        'avg_success_rate': []
    }
    #start with untrained model
    stats = evaluate_training(model, n_eval_episodes=evaluation_steps, deterministic=True, render=False)
    learning_curve['avg_cum_rewards'].append(stats['avg_cum_rewards'])
    learning_curve['avg_steps'].append(stats['avg_steps'])
    learning_curve['avg_success_rate'].append(stats['avg_success_rate'])
    for i in range(plot_length):
        model.learn(total_timesteps=train_steps)
        stats = evaluate_training(model, n_eval_episodes=evaluation_steps, deterministic=True, render=False)
        learning_curve['avg_cum_rewards'].append(stats['avg_cum_rewards'])
        learning_curve['avg_steps'].append(stats['avg_steps'])
        learning_curve['avg_success_rate'].append(stats['avg_success_rate'])
    return learning_curve




def main():

    env = gym.make("CartPole-v1", render_mode="rgb_array")
    model = PPO("MlpPolicy", env, verbose=1)

    #models with different reward functions
    env_shaped = CustomRewardWrapper(env, reward_type="shaped")
    model_shaped = PPO("MlpPolicy", env_shaped, verbose=1)

    env_balanced = CustomRewardWrapper(env, reward_type="balanced")
    model_balanced = PPO("MlpPolicy", env_balanced, verbose=1)

    env_stability = CustomRewardWrapper(env, reward_type="stability")
    model_stability = PPO("MlpPolicy", env_stability, verbose=1)

    env_distance_based = CustomRewardWrapper(env, reward_type="distance_based")
    model_distance_based = PPO("MlpPolicy", env_distance_based, verbose=1)


    # Creating learning curves with separate plots
    print("Generating learning curves...")
    curve_regular = learning_curve(model, train_steps=1000, evaluation_steps=100, plot_length=10)
    curve_shaped = learning_curve(model_shaped, train_steps=1000, evaluation_steps=100, plot_length=10)
    curve_balanced = learning_curve(model_balanced, train_steps=1000, evaluation_steps=100, plot_length=10)
    curve_stability = learning_curve(model_stability, train_steps=1000, evaluation_steps=100, plot_length=10)
    curve_distance_based = learning_curve(model_distance_based, train_steps=1000, evaluation_steps=100, plot_length=10)
    
    # Create separate plots for each metric
    plot_learning_curve_separate(curve_regular, "regular_model")
    plot_learning_curve_separate(curve_shaped, "shaped_model")
    plot_learning_curve_separate(curve_balanced, "balanced_model")
    plot_learning_curve_separate(curve_stability, "stability_model")
    plot_learning_curve_separate(curve_distance_based, "distance_based_model")
    


if __name__ == '__main__':
    main()













































##cartpole with wewebots
#try:
#     import gymnasium as gym
#     import numpy as np
#     from stable_baselines3 import PPO
#     from stable_baselines3.common.env_checker import check_env
# except Exception as e:
#     sys.exit(
#         e)

# class OpenAIGymEnvironment(Supervisor, gym.Env):
#     def __init__(self, max_episode_steps=1000):
#         super().__init__()
#         super().reset()
#         # Open AI Gym generic
#         self.delta =.1
#         self.theta_threshold_radians = 0.2
#         self.x_threshold = 0.3
#         high = np.array(
#             [
#                 self.x_threshold * 2,
#                 np.finfo(np.float32).max,
#                 self.theta_threshold_radians * 2,
#                 np.finfo(np.float32).max
#             ],
#             dtype=np.float32
#         )
#         self.action_space = gym.spaces.Discrete(2)
#         self.observation_space = gym.spaces.Box(-high, high, dtype=np.float32)
#         self.state = None
#         self.spec = gym.envs.registration.EnvSpec(id='WebotsEnv-v0', max_episode_steps=max_episode_steps)

#         # Environment specific
#         self.__timestep = int(self.getBasicTimeStep())
#         self.__wheels = []
#         self.__pendulum_sensor = None

#         # Tools
#         self.keyboard = self.getKeyboard()
#         self.keyboard.enable(self.__timestep)

#     def wait_keyboard(self):
#         while self.keyboard.getKey() != ord('Y'):
#             super().step(self.__timestep)

#     def reset(self, seed = None):
#         # Reset the simulation
#         super().reset(seed=None)

#         self.simulationResetPhysics()
#         self.simulationReset()
#         super().step(self.__timestep)

#         # Motors
#         self.__wheels = []
#         for name in ['back left wheel', 'back right wheel', 'front left wheel', 'front right wheel']:
#             wheel = self.getDevice(name)
#             wheel.setPosition(float('inf'))
#             wheel.setVelocity(0)
#             self.__wheels.append(wheel)

#         # Sensors
#         self.__pendulum_sensor = self.getDevice('position sensor')
#         self.__pendulum_sensor.enable(self.__timestep)

#         # Internals
#         super().step(self.__timestep)

#         # Open AI Gym generic (obs, info)
#         return (np.array([0, 0, 0, 0]).astype(np.float32),  {"agent": 0, "target": 0})

#     def step(self, action):
#         # Execute the action
#         for wheel in self.__wheels:
#             wheel.setVelocity(1.3 if action == 1 else -1.3)
#         super().step(self.__timestep)

#         # Observation
#         robot = self.getSelf()
#         endpoint = self.getFromDef("POLE_ENDPOINT")
#         self.state = np.array([robot.getPosition()[0], robot.getVelocity()[0],
#                                self.__pendulum_sensor.getValue(), endpoint.getVelocity()[4]])

#         # Done
#         done = bool(
#             self.state[0] < -self.x_threshold or
#             self.state[0] > self.x_threshold or
#             self.state[2] < -self.theta_threshold_radians or
#             self.state[2] > self.theta_threshold_radians
#         )
#         #make these more +_delta
#         success =  bool(
#             (self.state[1] > -self.delta and (self.state[1] < self.delta)) and
#             self.state[2] > -self.delta and self.state[2] < self.delta 
           
#         )

#         # Reward
#         reward = False if done else True


#         #replaced truncated with success
#         return self.state.astype(np.float32), reward, done, success, {}


# def main():
#     # Initialize the environmenty
#     env = OpenAIGymEnvironment()
#     check_env(env)
#     rewards_per_episode = []
#     steps_per_episode = []
#     success_rates = []
#     window_size = 10 
#     total_steps=0
#     total_reward = 0
#     # Train
#     model = PPO('MlpPolicy', env, n_steps=2048, verbose=1)
#     model.learn(total_timesteps=1e5)

#     # Replay
#     print('Training is finished, press `Y` for replay...')
#    # env.wait_keyboard()

#     (obs , info)= env.reset()
#     #each time we reach done, thats the end of an episode
#     for _ in range(100000):
#         action, _states = model.predict(obs)
#         #does it need to learn from each step?
#         obs, reward, done, success, info = env.step(action)
#         total_reward = total_reward + reward
#         total_steps+=1
#         #print(obs, reward, done, info)
#         if done or success:
#             (obs , info)= env.reset()
#             rewards_per_episode.append(total_reward)
#             steps_per_episode.append(total_steps)
#             success_rates.append(1 if success else 0)
#             total_reward =0
#             total_steps =0
            
#         stats = {
#         'rewards': rewards_per_episode,
#         'steps': steps_per_episode,
#         'success_rates': success_rates
#     }
#     plot_training_stats(rewards_per_episode, steps_per_episode, success_rates, window=10)

