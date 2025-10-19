import numpy as np
import matplotlib.pyplot as plt
import os
import argparse
from env.simulation import QuadSimulator, SimulationOptions

from profiles import FootForceProfile

N_LEGS = 4
N_JOINTS = 3

def quadruped_jump(motion: str = 'forward'):
    # Initialize simulation
    # Feel free to change these options! (except for control_mode and timestep)
    sim_options = SimulationOptions(
        on_rack=False,  # Whether to suspend the robot in the air (helpful for debugging)
        render=True,  # Whether to use the GUI visualizer (slower than running in the background)
        record_video=False,  # Whether to record a video to file (needs render=True)
        tracking_camera=True,  # Whether the camera follows the robot (instead of free)
    )
    simulator = QuadSimulator(sim_options)

    # TODO: set parameters for the foot force profile here
    Kp = np.array([400.0, 400.0, 400.0])
    Kd = np.array([8.0, 8.0, 8.0])
    Kd_joint = np.array([0.8, 0.8, 0.8])
    Kvmc = 200.0

    # Nominal position tuned using parameters sweep
    foot_height = 0.1
    hip_length = 0.0838 # simulator.config["link_length_hip"] = 0.0838

    if motion == 'forward':
        force_profile = FootForceProfile(f0=1.6, f1=0.7, Fx=140, Fy=0, Fz=300) # 10 consecutive jumps (parameter sweep + fine tuning)
        # force_profile = FootForceProfile(f0=1.5, f1=0.6, Fx=140, Fy=0, Fz=200) # Single jump (optuna optimization)

    elif motion == 'lateral_left' or motion == 'lateral_right':
        hip_length = 0.1 # increase hip length for lateral jumps
        force_profile = FootForceProfile(f0=1.5, f1=0.6, Fx=-38, Fy=60, Fz=200) # 10 consecutive jumps (parameter sweep + fine tuning)
        if motion == 'lateral_right':
            force_profile = FootForceProfile(f0=1.5, f1=0.6, Fx=-38, Fy=-60, Fz=200)
        
    elif motion == 'twist_clockwise' or motion == 'twist_counterclockwise':
        force_profile = FootForceProfile(f0=1.5, f1=0.6, Fx=0, Fy=220, Fz=200) # 10 consecutive jumps (parameter sweep + fine tuning)
    else:
        raise ValueError(f"Unknown motion type: {motion}")
    
    # Determine number of jumps to simulate
    n_jumps = 10 # Feel free to change this number
    jump_duration = force_profile.impulse_duration() + force_profile.idle_duration() # TODO: determine how long a jump takes
    n_steps = int((n_jumps * jump_duration + 0.6) / sim_options.timestep)
    
    ### ADDED ###
    # Data collection
    time_data = []
    phase_data = []
    force_data = []
    contacts_data = []
    robot_position = []
    robot_orientation = []
    leg_z_positions = []  # NEW: Store z-position for each leg
    current_time = 0.0
    ### END ADDED ###

    for step in range(n_steps):
        # If the simulator is closed, stop the loop
        if not simulator.is_connected():
            break

        # Step the oscillator
        force_profile.step(sim_options.timestep)

        ### ADDED ###
        # Collect data
        current_time += sim_options.timestep
        time_data.append(current_time)
        phase_data.append(force_profile.phase())
        force_data.append(force_profile.force().copy())
        contacts_data.append(np.any(simulator.get_foot_contacts()))
        robot_position.append(simulator.get_base_position())
        robot_orientation.append(simulator.get_base_orientation_roll_pitch_yaw())
        
        # NEW: Collect z-position for each leg
        leg_z_pos = []
        for leg_id in range(N_LEGS):
            _, p = simulator.get_jacobian_and_position(leg_id)
            leg_z_pos.append(p[2])  # z-coordinate is the third element
        leg_z_positions.append(leg_z_pos)

        ### END ADDED ###

        # Compute torques as motor targets
        # The convention is as follows:
        # - A 1D array where the torques for the 3 motors follow each other for each leg
        # - The first 3 elements are the hip, thigh, calf torques for the FR leg.
        # - The order of the legs is FR, FL, RR, RL (front/rear,right/left)
        # - The resulting torque array is therefore structured as follows:
        # [FR_hip, FR_thigh, FR_calf, FL_hip, FL_thigh, FL_calf, RR_hip, RR_thigh, RR_calf, RL_hip, RL_thigh, RL_calf]
        tau = np.zeros(N_JOINTS * N_LEGS)

        # TODO: implement the functions below, and add potential controller parameters as function parameters here
        tau += nominal_position(simulator, Kp, Kd, Kd_joint, foot_height, hip_length)
        tau += apply_force_profile(simulator, force_profile, motion)
        tau += gravity_compensation(simulator)
        
        # If touching the ground, add virtual model
        on_ground = np.all(simulator.get_foot_contacts())  # TODO: how do we know we're on the ground?
        if on_ground:
            tau += virtual_model(simulator, Kvmc) 

        # Set the motor commands and step the simulation
        simulator.set_motor_targets(tau)
        simulator.step()

    # Close the simulation
    simulator.close()
    
    ### NEW: Save all collected data ###
    leg_z_positions = np.array(leg_z_positions)  # Shape: (n_steps, 4)
    robot_position = np.array(robot_position)  # Shape: (n_steps, 3)
    robot_orientation = np.array(robot_orientation)  # Shape: (n_steps, 3)
    time_data = np.array(time_data)
    phase_data = np.array(phase_data)
    force_data = np.array(force_data)
    contacts_data = np.array(contacts_data)
    
    # Create data folder if it doesn't exist
    os.makedirs('data', exist_ok=True)
    
    # Save to file in data folder
    filename = os.path.join('data', f'simulation_data_{motion}_no_vmc.npz')
    np.savez(filename, 
             time=time_data,
             leg_z_pos=leg_z_positions,
             robot_position=robot_position,
             robot_orientation=robot_orientation,
             phase=phase_data,
             force=force_data,
             contacts=contacts_data,
             leg_names=['FR', 'FL', 'RR', 'RL'])
    
    print(f"Saved simulation data to {filename}")
    print(f"  Leg z-positions shape: {leg_z_positions.shape} (timesteps, legs)")
    print(f"  Robot position shape: {robot_position.shape} (timesteps, xyz)")
    print(f"  Robot orientation shape: {robot_orientation.shape} (timesteps, roll/pitch/yaw)")
    ### END NEW ###


def nominal_position(
    simulator: QuadSimulator,
    # OPTIONAL: add potential controller parameters here (e.g., gains)
    Kp: np.ndarray = np.array([400.0, 400.0, 400.0]),
    Kd: np.ndarray = np.array([8.0, 8.0, 8.0]),
    Kd_joint : np.ndarray = np.array([0.8, 0.8, 0.8]),
    foot_height: float = 0.1,
    hip_length: float = 0.0838 # simulator.config["link_length_hip"] = 0.0838
) -> np.ndarray:
    # All motor torques are in a single array
    tau = np.zeros(N_JOINTS * N_LEGS)

    for leg_id in range(N_LEGS):

        # TODO: compute nominal position torques for leg_id

        if leg_id in [0, 2]:  # Right legs (FR, RR)
            p_des = np.array([0, -hip_length, -foot_height])
        else:  # Left legs (FL, RL)
            p_des = np.array([0, hip_length, -foot_height])

        J, p = simulator.get_jacobian_and_position(leg_id)
        qd = simulator.get_motor_velocities(leg_id)
        v = J @ qd  

        # Cartesian PD control
        cartesian_control = J.T @ (Kp * (p_des - p) - Kd * v)

        # Joint damping
        joint_damping = -Kd_joint * qd

        # Total impedance torque 
        tau_i = cartesian_control + joint_damping
        
        # Store in torques array
        tau[leg_id * N_JOINTS : leg_id * N_JOINTS + N_JOINTS] = tau_i
    return tau


def virtual_model(
    simulator: QuadSimulator,
    # OPTIONAL: add potential controller parameters here (e.g., gains)
    Kvmc: float = 50.0
) -> np.ndarray:
    # All motor torques are in a single array
    tau = np.zeros(N_JOINTS * N_LEGS)
    R = simulator.get_base_orientation_matrix()
    P = R @ np.array([[ 1,  1, -1, -1], [-1,  1, -1,  1], [ 0,  0,  0,  0]])
    F_vmc = np.zeros((3, 4))
    F_vmc[2, :] = Kvmc * np.array([0, 0, 1]) @ P

    for leg_id in range(N_LEGS):

        # TODO: compute virtual model torques for leg_id
        J, _ = simulator.get_jacobian_and_position(leg_id)
        tau_i = J.T @ F_vmc[:, leg_id]

        # Store in torques array
        tau[leg_id * N_JOINTS : leg_id * N_JOINTS + N_JOINTS] = tau_i

    return tau

def gravity_compensation(
    simulator: QuadSimulator,
    # OPTIONAL: add potential controller parameters here (e.g., gains)
) -> np.ndarray:
    # All motor torques are in a single array
    tau = np.zeros(N_JOINTS * N_LEGS)
    mass = simulator.get_mass()
    F_gravity_per_leg = np.array([0, 0, -mass * 9.81 / N_LEGS])

    for leg_id in range(N_LEGS):
        
        # TODO: compute gravity compensation torques for leg_id
        J, _ = simulator.get_jacobian_and_position(leg_id)
        tau_i = J.T @ F_gravity_per_leg  

        # Store in torques array
        tau[leg_id * N_JOINTS : leg_id * N_JOINTS + N_JOINTS] = tau_i

    return tau


def apply_force_profile(
    simulator: QuadSimulator,
    force_profile: FootForceProfile,
    motion: str,
    # OPTIONAL: add potential controller parameters here (e.g., gains)
) -> np.ndarray:
    # All motor torques are in a single array
    tau = np.zeros(N_JOINTS * N_LEGS)
    F_base = force_profile.force()

    for leg_id in range(N_LEGS):

        # TODO: compute force profile torques for leg_id
        J, _ = simulator.get_jacobian_and_position(leg_id)

        F_leg = F_base.copy()

        if motion in ['twist_clockwise'] and leg_id in [0, 1]:
            F_leg[1] *= -1
        elif motion in ['twist_counterclockwise'] and leg_id in [2, 3]:
            F_leg[1] *= -1

        tau_i = J.T @ F_leg

        # Store in torques array
        tau[leg_id * N_JOINTS : leg_id * N_JOINTS + N_JOINTS] = tau_i

    return tau
import numpy as np
import matplotlib.pyplot as plt
import os

def analyse_vmc_effects():
    # Load data from both files
    data_no_vmc = np.load('data/simulation_data_forward_no_vmc.npz')
    data_with_vmc = np.load('data/simulation_data_forward.npz')
    
    # Extract data
    time_no_vmc = data_no_vmc['time']
    time_vmc = data_with_vmc['time']
    
    leg_z_no_vmc = data_no_vmc['leg_z_pos']
    leg_z_vmc = data_with_vmc['leg_z_pos']
    
    pos_no_vmc = data_no_vmc['robot_position']
    pos_vmc = data_with_vmc['robot_position']
    
    orient_no_vmc = data_no_vmc['robot_orientation']
    orient_vmc = data_with_vmc['robot_orientation']
    
    leg_names = data_no_vmc['leg_names']
    
    # Create figure with subplots
    fig = plt.figure(figsize=(10, 4))
    
    # Plot 1: Robot position (x, y, z)
    ax = plt.subplot(1, 2, 1)
    ax.plot(time_no_vmc, pos_no_vmc[:, 0], '--', label='X (No VMC)', linewidth=2)
    ax.plot(time_vmc, pos_vmc[:, 0], '-', label='X (With VMC)', linewidth=2)
    ax.plot(time_no_vmc, pos_no_vmc[:, 1], '--', label='Y (No VMC)', linewidth=2)
    ax.plot(time_vmc, pos_vmc[:, 1], '-', label='Y (With VMC)', linewidth=2)
    ax.plot(time_no_vmc, pos_no_vmc[:, 2], '--', label='Z (No VMC)', linewidth=2)
    ax.plot(time_vmc, pos_vmc[:, 2], '-', label='Z (With VMC)', linewidth=2)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Position (m)')
    ax.set_title('Robot Base Position')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Robot orientation (roll, pitch, yaw)
    ax = plt.subplot(1, 2, 2)
    ax.plot(time_no_vmc, orient_no_vmc[:, 0], '--', label='Roll (No VMC)', linewidth=2)
    ax.plot(time_vmc, orient_vmc[:, 0], '-', label='Roll (With VMC)', linewidth=2)
    ax.plot(time_no_vmc, orient_no_vmc[:, 1], '--', label='Pitch (No VMC)', linewidth=2)
    ax.plot(time_vmc, orient_vmc[:, 1], '-', label='Pitch (With VMC)', linewidth=2)
    ax.plot(time_no_vmc, orient_no_vmc[:, 2], '--', label='Yaw (No VMC)', linewidth=2)
    ax.plot(time_vmc, orient_vmc[:, 2], '-', label='Yaw (With VMC)', linewidth=2)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Angle (rad)')
    ax.set_title('Robot Base Orientation')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save figure
    os.makedirs('images', exist_ok=True)
    plt.savefig('images/vmc_comparison.png', dpi=300, bbox_inches='tight')
    print("Saved comparison plot to images/vmc_comparison.png")

    plt.show()

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='Quadruped jumping simulation with different motion types')
    parser.add_argument('--motion', 
                       type=str, 
                       choices=['forward', 'lateral_left', 'lateral_right', 'twist_clockwise', 'twist_counterclockwise'],
                       default='forward',
                       help='Type of motion for the quadruped jump')
    args = parser.parse_args()
    # quadruped_jump(motion=args.motion)
    analyse_vmc_effects()