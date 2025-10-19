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
        # force_profile = FootForceProfile(f0=1.73, f1=0.6, Fx=175.8, Fy=0, Fz=345.4) # Single jump (optuna optimization)
        # force_profile = FootForceProfile(f0=1.73, f1=0.5, Fx=175.8, Fy=0, Fz=345.0) # fastest forward hopping (optuna optimization)

    elif motion == 'lateral_left' or motion == 'lateral_right':
        hip_length = 0.1 # increase hip length for lateral jumps
        #  force_profile = FootForceProfile(f0=1.5, f1=0.6, Fx=-38, Fy=60, Fz=200) # 10 consecutive jumps (parameter sweep + fine tuning)
        force_profile = FootForceProfile(f0=1.56, f1=0.6, Fx=-48.6, Fy=62.1, Fz=247.3) # Single jump (optuna optimization)
        if motion == 'lateral_right':
            force_profile = FootForceProfile(f0=1.5, f1=0.6, Fx=-38, Fy=-60, Fz=200)
        
    elif motion == 'twist_clockwise' or motion == 'twist_counterclockwise':
        # force_profile = FootForceProfile(f0=1.5, f1=0.6, Fx=0, Fy=220, Fz=280) # 10 consecutive jumps (parameter sweep + fine tuning)
        force_profile = FootForceProfile(f0=1.78, f1=0.6, Fx=0, Fy=291.0, Fz=347.0) # Single jump (optuna optimization)
    else:
        raise ValueError(f"Unknown motion type: {motion}")
    
    # Determine number of jumps to simulate
    n_jumps = 10 # Feel free to change this number
    jump_duration = force_profile.impulse_duration() + force_profile.idle_duration() # TODO: determine how long a jump takes
    n_steps = int((n_jumps * jump_duration) / sim_options.timestep)
    
    ### ADDED ###
    # Data collection
    time_data = []
    phase_data = []
    force_data = []
    contacts_data = []
    robot_position = []
    robot_orientation = []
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

    robot_position = np.array(robot_position) # [x, y, z]  
    print(robot_position[-1, 1] - robot_position[0, 1])
    print(robot_position[-1, 0] - robot_position[0, 0])
    robot_orientation = np.array(robot_orientation)  # [roll, pitch, yaw]
    print(robot_orientation[-1, 2] - robot_orientation[0, 2])

    # OPTIONAL: add additional functions here (e.g., plotting)
    # plot_force_profile(time_data, phase_data, force_data, contacts_data, force_profile, robot_position, robot_orientation)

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

def plot_force_profile(time_data, phase_data, force_data, contacts_data, force_profile, robot_position, robot_orientation):
    force_data = np.array(force_data)
    fig, axes = plt.subplots(4, 1, figsize=(15, 10))
    
    # Plot 1: Phase over time
    ax1 = axes[0]
    ax1.plot(time_data, phase_data, 'b-', linewidth=2, label='Phase')
    ax1.axhline(y=np.pi, color='r', linestyle='--', label='π (impulse/idle boundary)')
    ax1.fill_between(time_data, 0, 2*np.pi, 
                     where=np.array(phase_data) >= np.pi, 
                     alpha=0.3, color='orange', label='Impulse phase (f0)')
    ax1.fill_between(time_data, 0, 2*np.pi, 
                     where=np.array(phase_data) < np.pi, 
                     alpha=0.3, color='cyan', label='Idle phase (f1)')
    ax1.set_ylabel('Phase (rad)')
    ax1.set_title('Oscillator Phase')
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim([0, 2*np.pi])
    
    # Plot 2: Forces over time
    ax2 = axes[1]
    ax2.plot(time_data, force_data[:, 0], 'r-', label='Fx', linewidth=2)
    ax2.plot(time_data, force_data[:, 1], 'g-', label='Fy', linewidth=2)
    ax2.plot(time_data, force_data[:, 2], 'b-', label='Fz', linewidth=2)
    ax2.axhline(y=0, color='k', linestyle='-', alpha=0.3)
    ax2.set_ylabel('Force (N)')
    ax2.set_title('Foot Force Profile')
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)
    

    ax3 = axes[2]
    ax3.plot(time_data, np.array(robot_position)[:, 0], 'm-', label='Robot X Position', linewidth=2)
    ax3.plot(time_data, np.array(robot_position)[:, 1], 'c-', label='Robot Y Position', linewidth=2)
    ax3.plot(time_data, np.array(robot_position)[:, 2], 'y-', label='Robot Z Position', linewidth=2)
    ax3.set_xlabel('Time (s)')
    ax3.set_ylabel('Robot Position (m)')
    ax3.set_title('Robot Position')
    ax3.legend(loc='upper right')
    ax3.grid(True, alpha=0.3)

    ax4 = axes[3]
    ax4.plot(time_data, np.array(robot_orientation)[:, 0], 'm-', label='Robot Roll', linewidth=2)
    ax4.plot(time_data, np.array(robot_orientation)[:, 1], 'c-', label='Robot Pitch', linewidth=2)
    ax4.plot(time_data, np.array(robot_orientation)[:, 2], 'y-', label='Robot Yaw', linewidth=2)
    ax4.set_xlabel('Time (s)')
    ax4.set_ylabel('Robot Orientation (rad)')
    ax4.set_title('Robot Orientation')
    ax4.legend(loc='upper right')
    ax4.grid(True, alpha=0.3)

    image_dir = 'images'
    if not os.path.exists(image_dir):
        os.makedirs(image_dir)
        
    plt.tight_layout()
    plt.savefig(os.path.join(image_dir, 'force_profile_analysis.png'), dpi=150)
    print("Force profile plot saved as 'images/force_profile_analysis.png'")
    plt.show()

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='Quadruped jumping simulation with different motion types')
    parser.add_argument('--motion', 
                       type=str, 
                       choices=['forward', 'lateral_left', 'lateral_right', 'twist_clockwise', 'twist_counterclockwise'],
                       default='forward',
                       help='Type of motion for the quadruped jump')
    args = parser.parse_args()
    quadruped_jump(motion=args.motion)