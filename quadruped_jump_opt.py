import optuna
import numpy as np
import argparse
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
    # Initialize simulation
    # Feel free to change these options! (except for control_mode and timestep)
    sim_options = SimulationOptions(
        on_rack=False,  # Whether to suspend the robot in the air (helpful for debugging)
        render=False,  # Whether to use the GUI visualizer (slower than running in the background)
        record_video=False,  # Whether to record a video to file (needs render=True)
        tracking_camera=True,  # Whether the camera follows the robot (instead of free)
    )
    simulator = QuadSimulator(sim_options)

    # Create a maximization problem
    objective = partial(evaluate_jumping, simulator=simulator, motion=motion)
    sampler = optuna.samplers.TPESampler(seed=42)
    study = optuna.create_study(
        study_name="Quadruped Jumping Optimization",
        sampler=sampler,
        direction="maximize",
    )

    # Run the optimization
    # You can change the number of trials here
    study.optimize(objective, n_trials=20)

    # Close the simulation
    simulator.close()

    # Log the results
    print("Best value:", study.best_value)
    print("Best params:", study.best_params)

    # OPTIONAL: add additional functions here (e.g., plotting, recording to file)
    # E.g., cycling through all the evaluated parameters and values:
    for trial in study.get_trials():
        trial.number  # Number of the trial
        trial.params  # Used parameters
        trial.value  # Resulting objective function value


def evaluate_jumping(trial: Trial, simulator: QuadSimulator, motion: str) -> float:

    Kp = np.array([500.0, 500.0, 300.0])
    Kd = np.array([40.0, 40.0, 30.0])
    Kp = np.array([500.0, 500.0, 300.0])
    Kd = np.array([40.0, 40.0, 30.0])
    Kvmc = 50
    foot_height = 0.15
    foot_height = 0.15 
    hip_length = 0.0838

    # TODO: pick optimization variables
    # The following function creates an optimization variable with given name and lower and upper bounds
    # You can then plug in the value in your controller
    if motion == 'forward':
        Fx_variable = trial.suggest_float(name="Fx", low=140.0, high=160.0)
        Fz_variable = trial.suggest_float(name="Fz", low=110.0, high=130.0)
        f0_variable = trial.suggest_float(name="f0", low=1.5, high=1.9)
        f1_variable = trial.suggest_float(name="f1", low=0.8, high=1.2)
        force_profile = FootForceProfile(f0=f0_variable, f1=f1_variable, Fx=Fx_variable, Fy=0, Fz=Fz_variable)
    elif motion == 'lateral_left':
        pass
    elif motion == 'lateral_right':
        pass
    elif motion == 'twist_clockwise' or motion == 'twist_counterclockwise':
        pass
    else:
        raise ValueError(f"Unknown motion type: {motion}")

    # Reset the simulation
    simulator.reset()

    # Extract simulation options
    sim_options = simulator.options

    # Determine number of jumps to simulate
    n_jumps = 20  # Feel free to change this number
    jump_duration = force_profile.impulse_duration() + force_profile.idle_duration()  # TODO: determine how long a jump takes
    n_steps = int(n_jumps * jump_duration / sim_options.timestep)

    ### ADDED
    robot_position = []
    robot_orientation = []
    ### END ADDED

    for _ in range(n_steps):
        # Step the oscillator
        force_profile.step(sim_options.timestep)

        ### ADDED
        robot_position.append(simulator.get_base_position())
        robot_orientation.append(simulator.get_base_orientation_roll_pitch_yaw())
        ### END ADDED

        # Compute torques as motor targets (reuses your controller functions)
        # OPTIONAL: add potential extra controller parameters here
        tau = np.zeros(N_JOINTS * N_LEGS)
        tau += nominal_position(simulator, Kp, Kd, foot_height, hip_length)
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
        forward_distance = robot_position[-1, 0] - robot_position[0, 0]
        lateral_deviation = np.std(robot_position[:, 1])
        roll, pitch, yaw = np.std(robot_orientation[:, 0]), np.std(robot_orientation[:, 1]), np.std(robot_orientation[:, 2])
        fell = np.min(robot_position[:, 2]) < 0.06  # Fell if z < 0.06m
        print(f"Trial {trial.number}: Forward Distance = {forward_distance:.3f}, Lateral Deviation STD = {lateral_deviation:.3f}, Roll STD = {roll:.3f}, Pitch STD = {pitch:.3f}, Fell = {fell}")

        # Compute the objective value
        objective = forward_distance - 2.0 * lateral_deviation - 1.0 * (roll + pitch + yaw) - 5.0 * fell
    elif motion == 'lateral_left':
        pass
    elif motion == 'lateral_right':
        pass
    elif motion == 'twist_clockwise' or motion == 'twist_counterclockwise':
        pass
    else:
        raise ValueError(f"Unknown motion type: {motion}")
    
    return objective # Return the computed objective value


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='Quadruped jumping simulation with different motion types')
    parser.add_argument('--motion', 
                       type=str, 
                       choices=['forward', 'lateral_left', 'lateral_right', 'twist_clockwise', 'twist_counterclockwise'],
                       default='forward',
                       help='Type of motion for the quadruped jump')
    args = parser.parse_args()
    quadruped_jump_optimization(motion=args.motion)