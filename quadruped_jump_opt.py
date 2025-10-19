import optuna
import numpy as np
import argparse
import matplotlib.pyplot as plt
import os
from datetime import datetime
from functools import partial
from optuna.trial import Trial
from env.simulation import QuadSimulator, SimulationOptions
from profiles import FootForceProfile

from quadruped_jump import (
    nominal_position,
    gravity_compensation,
    apply_force_profile,
    virtual_model,
)

N_LEGS = 4
N_JOINTS = 3

def quadruped_jump_optimization(motion: str = 'forward'):

    # seeds = [40, 41, 42, 43, 44]
    seeds = [40]
    for seed in seeds:

        # Initialize simulation
        # Feel free to change these options! (except for control_mode and timestep)
        sim_options = SimulationOptions(
            on_rack=False,  # Whether to suspend the robot in the air (helpful for debugging)
            render=False,  # Whether to use the GUI visualizer (slower than running in the background)
            record_video=False,  # Whether to record a video to file (needs render=True)
            tracking_camera=True,  # Whether the camera follows the robot (instead of free)
        )
        simulator = QuadSimulator(sim_options)

        objective = partial(evaluate_jumping, simulator=simulator, motion=motion)
        sampler = optuna.samplers.TPESampler(seed=seed)
        study = optuna.create_study(
            study_name="Quadruped Jumping Optimization",
            sampler=sampler,
            direction="maximize",
        )

        # Run the optimization
        # You can change the number of trials here
        study.optimize(objective, n_trials=50)

        # Close the simulation
        simulator.close()

        # OPTIONAL: add additional functions here (e.g., plotting, recording to file)
        # E.g., cycling through all the evaluated parameters and values:
        # Print best trial info
        best_trial = study.best_trial
        print(f"\nBest Trial: {best_trial.number}")
        print(f"Best Value: {best_trial.value}")
        print(f"Best Parameters: {best_trial.params}")

        # Create data folder if it doesn't exist
        os.makedirs('data', exist_ok=True)

        # File path
        results_file = f'data/optuna_results_{motion}_speed.npz'

        # Load existing results if file exists
        if os.path.exists(results_file):
            existing_data = np.load(results_file, allow_pickle=True)
            timestamps = existing_data['timestamps'].tolist()
            trial_numbers = existing_data['trial_numbers'].tolist()
            best_values = existing_data['best_values'].tolist()
            best_params = existing_data['best_params'].tolist()
            seeds = existing_data['seeds'].tolist()
        else:
            timestamps = []
            trial_numbers = []
            best_values = []
            best_params = []
            seeds = []

        # Append new result
        timestamps.append(datetime.now().isoformat())
        trial_numbers.append(best_trial.number)
        best_values.append(best_trial.value)
        best_params.append(best_trial.params)
        seeds.append(seed)  # Make sure you have a seed variable defined

        # Save back to file
        np.savez(results_file,
                timestamps=np.array(timestamps, dtype=object),
                trial_numbers=np.array(trial_numbers),
                best_values=np.array(best_values),
                best_params=np.array(best_params, dtype=object),
                seeds=np.array(seeds))

        print(f"\nSaved results to {results_file}")
        print(f"Total runs saved: {len(best_values)}")

    visualize_results(motion)

def evaluate_jumping(trial: Trial, simulator: QuadSimulator, motion: str) -> float:

    Kp = np.array([400.0, 400.0, 400.0])
    Kd = np.array([8.0, 8.0, 8.0])
    Kd_joint = np.array([0.8, 0.8, 0.8])
    Kvmc = 200.0
    foot_height = 0.1
    hip_length = 0.0838

    # TODO: pick optimization variables
    # The following function creates an optimization variable with given name and lower and upper bounds
    # You can then plug in the value in your controller
    if motion == 'forward':
        Fx_variable = trial.suggest_float(name="Fx", low=120, high=180.0)
        Fz_variable = trial.suggest_float(name="Fz", low=200, high=350.0)
        f0_variable = trial.suggest_float(name="f0", low=1.2, high=1.8)
        force_profile = FootForceProfile(f0=f0_variable, f1=0.6, Fx=Fx_variable, Fy=0, Fz=Fz_variable)
    elif motion == 'lateral_left':
        hip_length = 0.1 # increase hip length for lateral jumps
        Fx_variable = trial.suggest_float(name="Fx", low=-60, high=0.0)
        Fy_variable = trial.suggest_float(name="Fy", low=30.0, high=80.0)
        Fz_variable = trial.suggest_float(name="Fz", low=150, high=250.0)
        f0_variable = trial.suggest_float(name="f0", low=1.2, high=1.8)
        force_profile = FootForceProfile(f0=f0_variable, f1=0.6, Fx=Fx_variable, Fy=Fy_variable, Fz=Fz_variable)
    elif motion == 'twist_counterclockwise':
        Fy_variable = trial.suggest_float(name="Fy", low=180.0, high=300.0)
        Fz_variable = trial.suggest_float(name="Fz", low=200, high=350.0)
        f0_variable = trial.suggest_float(name="f0", low=1.2, high=1.8)
        force_profile = FootForceProfile(f0=f0_variable, f1=0.6, Fx=0.0, Fy=Fy_variable, Fz=Fz_variable)
    else:
        raise ValueError(f"Unknown motion type: {motion}")

    # Reset the simulation
    simulator.reset()

    # Extract simulation options
    sim_options = simulator.options

    # Determine number of jumps to simulate
    n_jumps = 10  # Feel free to change this number
    jump_duration = force_profile.impulse_duration() + force_profile.idle_duration()  # TODO: determine how long a jump takes
    n_steps = int((n_jumps * jump_duration) / sim_options.timestep)

    robot_position = []
    robot_orientation = []

    for _ in range(n_steps):
        # Step the oscillator
        force_profile.step(sim_options.timestep)

        robot_position.append(simulator.get_base_position())
        robot_orientation.append(simulator.get_base_orientation_roll_pitch_yaw())

        # Compute torques as motor targets (reuses your controller functions)
        # OPTIONAL: add potential extra controller parameters here
        tau = np.zeros(N_JOINTS * N_LEGS)
        tau += nominal_position(simulator, Kp, Kd, Kd_joint, foot_height, hip_length)
        tau += apply_force_profile(simulator, force_profile, motion)
        tau += gravity_compensation(simulator)

        # If touching the ground, add virtual model
        on_ground = np.any(simulator.get_foot_contacts())  # TODO: how do we know we're on the ground?
        if on_ground:
            tau += virtual_model(simulator, Kvmc)

        # Set the motor commands and step the simulation
        simulator.set_motor_targets(tau)
        simulator.step()

    # TODO: implement an objective function and return its value
    # Note: the objective function is maximized!
    robot_position = np.array(robot_position) # [x, y, z]
    robot_orientation = np.array(robot_orientation)  # [roll, pitch, yaw]

    if motion == 'forward':
        forward_distance = robot_position[-1, 0] - robot_position[0, 0] # Optimize forward distance
        objective = forward_distance
            
        fell = np.min(robot_position[:, 2]) < 0.06
        if fell:
            objective = 0.0  # Penalize falling
        print(f"Trial {trial.number}: Objective = {objective:.3f}, Fell = {fell}")
        
    elif motion == 'lateral_left':
        lateral_distance = robot_position[-1, 1] - robot_position[0, 1] # Optimize lateral distance
        longitudinal_deviation = np.abs(robot_position[-1, 0] - robot_position[0, 0]) # Penalize forward/backward deviation
        objective = lateral_distance - 0.5*longitudinal_deviation
        fell = np.min(robot_position[:, 2]) < 0.06
        if fell:
            objective = 0.0  # Penalize falling
        print(f"Trial {trial.number}: Objective = {objective:.3f}, Lateral = {lateral_distance:.3f}, Longitudinal = {longitudinal_deviation:.3f}, Fell = {fell}")

    elif motion == 'twist_counterclockwise':
        yaw_change = 0.0
        for i in range(1, robot_orientation.shape[0]):
            delta_yaw = robot_orientation[i, 2] - robot_orientation[i-1, 2]
            delta_yaw = (delta_yaw + np.pi) % (2 * np.pi) - np.pi
            yaw_change += delta_yaw
        yaw_change = abs(yaw_change)  # Optimize total yaw change
        objective = yaw_change
        fell = np.min(robot_position[:, 2]) < 0.06
        if fell:
            objective = 0.0  # Penalize falling
        print(f"Trial {trial.number}: Objective = {objective:.3f}, Fell = {fell}")
    else:
        raise ValueError(f"Unknown motion type: {motion}")
    
    return objective # Return the computed objective value

def visualize_results(motion):

    data = np.load(f'data/optuna_results_{motion}.npz', allow_pickle=True)
    
    best_values = data['best_values']
    best_params = data['best_params']
    
    # Extract all parameter names from the first entry
    param_names = list(best_params[0].keys())
    
    # Collect values for each parameter
    param_values = {}
    for param_name in param_names:
        param_values[param_name] = [params[param_name] for params in best_params]
    
    # Number of plots needed (objective + all parameters)
    n_plots = len(param_names) + 1
    n_cols = len(param_names) + 1
    n_rows = int(np.ceil(n_plots / n_cols))
    
    # Create figure
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 2.5 * n_rows))
    axes = axes.flatten()
    
    # Plot 1: Objective function
    ax = axes[0]
    bp = ax.boxplot([best_values], tick_labels=['Objective'], patch_artist=True)
    bp['boxes'][0].set_facecolor('lightblue')
    ax.set_ylabel('Value')
    ax.grid(True, alpha=0.3)

    
    # Plot parameters
    for i, param_name in enumerate(param_names):
        ax = axes[i+1]
        values = param_values[param_name]
        
        bp = ax.boxplot([values], tick_labels=[param_name], patch_artist=True)
        bp['boxes'][0].set_facecolor('lightgreen')
        ax.set_ylabel('Value')
        ax.grid(True, alpha=0.3)
    
    # Hide unused subplots
    for i in range(n_plots, len(axes)):
        axes[i].axis('off')
    
    plt.tight_layout()
    
    # Save figure
    os.makedirs('images', exist_ok=True)
    plt.savefig(f'images/optuna_boxplots_{motion}.png', dpi=300, bbox_inches='tight')
    print(f"Saved box plots to images/optuna_boxplots_{motion}.png")
    
    # Print summary statistics
    print("\n=== Summary Statistics ===")
    print(f"Objective Function: Mean={np.mean(best_values):.4f}, Std={np.std(best_values):.4f}")
    for param_name in param_names:
        values = param_values[param_name]
        print(f"{param_name}: Mean={np.mean(values):.4f}, Std={np.std(values):.4f}")
    
    plt.show()

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='Quadruped jumping simulation with different motion types')
    parser.add_argument('--motion', 
                       type=str, 
                       choices=['forward', 'lateral_left', 'twist_counterclockwise'],
                       default='forward',
                       help='Type of motion for the quadruped jump')
    args = parser.parse_args()
    quadruped_jump_optimization(motion=args.motion)
    # visualize_results(args.motion)
