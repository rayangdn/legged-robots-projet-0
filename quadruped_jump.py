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
        record_video=True,  # Whether to record a video to file (needs render=True)
        tracking_camera=True,  # Whether the camera follows the robot (instead of free)
    )
    simulator = QuadSimulator(sim_options)

    # TODO: set parameters for the foot force profile here
    Kp = np.array([500.0, 500.0, 300.0])
    Kd = np.array([40.0, 40.0, 30.0])
    Kvmc = 50 
    foot_height = 0.15
    hip_length = 0.0838

    if motion == 'forward':
        force_profile = FootForceProfile(f0=2.0980 , f1=1.0987 , Fx=48.7270 , Fy=0, Fz=127.5357 )
    elif motion == 'lateral_left':
        force_profile = FootForceProfile(f0=1.5, f1=1, Fx=0, Fy=50, Fz=160)
        # NEEDS TO TUNE
    elif motion == 'lateral_right':
        force_profile = FootForceProfile(f0=2, f1=2, Fx=12, Fy=-50, Fz=100)
    elif motion == 'twist_clockwise' or motion == 'twist_counterclockwise':
        force_profile = FootForceProfile(f0=1.5, f1=1.6, Fx=0, Fy=100, Fz=100) 
    else:
        raise ValueError(f"Unknown motion type: {motion}")
    
    # Determine number of jumps to simulate
    n_jumps = 15  # Feel free to change this number
    jump_duration = force_profile.impulse_duration() + force_profile.idle_duration()  # TODO: determine how long a jump takes
    total_time = (n_jumps + 0.5) * jump_duration  
    n_steps = int(total_time / sim_options.timestep)

    #n_steps = int(n_jumps * jump_duration / sim_options.timestep)
    ### n_steps = int(n_jumps * jump_duration / sim_options.timestep)
    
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

    for steps in range(n_steps):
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

    # Close the simulation
    simulator.close()

    # OPTIONAL: add additional functions here (e.g., plotting)
    plot_force_profile(time_data, phase_data, force_data, contacts_data, force_profile, robot_position, robot_orientation)


def nominal_position(
    simulator: QuadSimulator,
    # OPTIONAL: add potential controller parameters here (e.g., gains)
    Kp: np.ndarray = np.array([500.0, 500.0, 300.0]),
    Kd: np.ndarray = np.array([30.0, 30.0, 20.0]),
    foot_height: float = 0.15,
    hip_length: float = 0.0838 # simulator.config["link_length_hip"] = 0.0838
) -> np.ndarray:
    # All motor torques are in a single array
    tau = np.zeros(N_JOINTS * N_LEGS)

    for leg_id in range(N_LEGS):

        # TODO: compute nominal position torques for leg_id

        if leg_id in [0, 2]:  # Right legs
            p_des = np.array([0, -hip_length, -foot_height])
        else:  # Left legs
            p_des = np.array([0, hip_length, -foot_height])

        J, p = simulator.get_jacobian_and_position(leg_id)
        qd = simulator.get_motor_velocities(leg_id)
        v = J @ qd  
        tau_i = J.T @ (Kp * (p_des - p) - Kd * v)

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

    ### ADDED ###
    R = simulator.get_base_orientation_matrix()
    P = R @ np.array([[ 1,  1, -1, -1], [-1,  1, -1,  1], [ 0,  0,  0,  0]])
    F_vmc = np.zeros((3, 4))
    F_vmc[2, :] = Kvmc * np.array([0, 0, 1]) @ P
    ### END ADDED ###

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

    # ADDED ###
    mass = simulator.get_mass()
    F_gravity_per_leg = np.array([0, 0, -mass * 9.81 / N_LEGS])
    ### END ADDED ###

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

    # ADDED ###
    F_base = force_profile.force()
    ### END ADDED ###

    for leg_id in range(N_LEGS):

        # TODO: compute force profile torques for leg_id
        J, _ = simulator.get_jacobian_and_position(leg_id)

        F_leg = F_base.copy()

        if motion in ['twist_clockwise'] and leg_id in [0, 1]:
            F_leg[1] *= -1
        elif motion in ['twist_counterclockwise'] and leg_id in [2, 3]:
            F_leg[1] *= -1
        elif motion in ['lateral_left'] and leg_id in [0, 1]:
            F_leg[2] *= 0.95




        tau_i = J.T @ F_leg
        # Store in torques array
        tau[leg_id * N_JOINTS : leg_id * N_JOINTS + N_JOINTS] = tau_i

    return tau



def plot_force_profile(time_data, phase_data, force_data, contacts_data, force_profile, robot_position, robot_orientation):
    force_data = np.array(force_data)
    fig, axes = plt.subplots(5, 1, figsize=(15, 10))



    force_data = np.array(force_data)
    robot_orientation = np.array(robot_orientation)
    time_data = np.array(time_data)
    contacts_data = np.array(contacts_data)
    robot_position = np.array(robot_position)
    
    # Calculate total displacement
    initial_position = robot_position[0]
    final_position = robot_position[-1]
    
    forward_distance = final_position[0] - initial_position[0]
    lateral_distance = final_position[1] - initial_position[1]
    vertical_distance = final_position[2] - initial_position[2]
    total_horizontal_distance = np.sqrt(forward_distance**2 + lateral_distance**2)
    
    print("\n=== Total Displacement After All Jumps ===")
    print(f"Forward (X) displacement: {forward_distance:.3f} m")
    print(f"Lateral (Y) displacement: {lateral_distance:.3f} m")
    print(f"Vertical (Z) displacement: {vertical_distance:.3f} m")
    print(f"Total horizontal displacement: {total_horizontal_distance:.3f} m")
    
    # Analyze yaw - just print at specific times
    print("\n=== Yaw Analysis ===")
    print(f"Initial yaw (t={time_data[0]:.2f}s): {np.degrees(robot_orientation[0, 2]):.2f}°")
    print(f"Final yaw (t={time_data[-1]:.2f}s): {np.degrees(robot_orientation[-1, 2]):.2f}°")
    print(f"Total yaw change: {np.degrees(robot_orientation[-1, 2] - robot_orientation[0, 2]):.2f}°")
    
    # Print yaw per jump (estimate based on time)
    jump_duration = force_profile.impulse_duration() + force_profile.idle_duration()
    n_jumps = int(time_data[-1] / jump_duration)
    print(f"\nEstimated yaw per jump (total / {n_jumps} jumps): {np.degrees(robot_orientation[-1, 2] - robot_orientation[0, 2]) / n_jumps:.2f}°")
    
    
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
    
    # Plot 3: Ground contact
    ax3 = axes[2]
    ax3.fill_between(time_data, 0, 1, 
                     where=contacts_data, 
                     alpha=0.5, color='brown', label='On ground')
    ax3.set_xlabel('Time (s)')
    ax3.set_ylabel('Ground Contact')
    ax3.set_title('Ground Contact Status')
    ax3.set_ylim([0, 1])
    ax3.legend(loc='upper right')
    ax3.grid(True, alpha=0.3)

    ax4 = axes[3]
    ax4.plot(time_data, np.array(robot_position)[:, 0], 'm-', label='Robot X Position', linewidth=2)
    ax4.plot(time_data, np.array(robot_position)[:, 1], 'c-', label='Robot Y Position', linewidth=2)
    ax4.plot(time_data, np.array(robot_position)[:, 2], 'y-', label='Robot Z Position', linewidth=2)
    ax4.set_xlabel('Time (s)')
    ax4.set_ylabel('Robot Position (m)')
    ax4.set_title('Robot Position')
    ax4.legend(loc='upper right')
    ax4.grid(True, alpha=0.3)

    ax5 = axes[4]
    ax5.plot(time_data, np.array(robot_orientation)[:, 0], 'm-', label='Robot Roll', linewidth=2)
    ax5.plot(time_data, np.array(robot_orientation)[:, 1], 'c-', label='Robot Pitch', linewidth=2)
    ax5.plot(time_data, np.array(robot_orientation)[:, 2], 'y-', label='Robot Yaw', linewidth=2)
    ax5.set_xlabel('Time (s)')
    ax5.set_ylabel('Robot Orientation (rad)')
    ax5.set_title('Robot Orientation')
    ax5.legend(loc='upper right')
    ax5.grid(True, alpha=0.3)

    image_dir = 'images'
    if not os.path.exists(image_dir):
        os.makedirs(image_dir)
        

    ax5 = axes[4]
    ax5.plot(time_data, np.array(robot_orientation)[:, 0], 'm-', label='Robot Roll', linewidth=2)
    ax5.plot(time_data, np.array(robot_orientation)[:, 1], 'c-', label='Robot Pitch', linewidth=2)
    ax5.plot(time_data, np.array(robot_orientation)[:, 2], 'y-', label='Robot Yaw', linewidth=2)
    ax5.set_xlabel('Time (s)')
    ax5.set_ylabel('Robot Orientation (rad)')
    ax5.set_title('Robot Orientation')
    ax5.legend(loc='upper right')
    ax5.grid(True, alpha=0.3)

    image_dir = 'images'
    if not os.path.exists(image_dir):
        os.makedirs(image_dir)
        
    plt.tight_layout()
    plt.savefig(os.path.join(image_dir, 'force_profile_analysis.png'), dpi=150)
    print("Force profile plot saved as 'images/force_profile_analysis.png'")
    plt.savefig(os.path.join(image_dir, 'force_profile_analysis.png'), dpi=150)
    print("Force profile plot saved as 'images/force_profile_analysis.png'")
    plt.show()
    '''force_data = np.array(force_data)
    robot_orientation = np.array(robot_orientation)
    time_data = np.array(time_data)
    contacts_data = np.array(contacts_data)
    
    # Find all landing indices (air -> all 4 legs on ground transitions)
    contacts_int = contacts_data.astype(int)
    all_landing_indices = np.where(np.diff(contacts_int) == 1)[0] + 1
    
    # Filter out rapid consecutive landings (within 0.3 seconds)
    min_time_between_jumps = 0.3
    filtered_landing_indices = []
    if len(all_landing_indices) > 0:
        filtered_landing_indices.append(all_landing_indices[0])
        for landing_idx in all_landing_indices[1:]:
            last_landing_time = time_data[filtered_landing_indices[-1]]
            current_landing_time = time_data[landing_idx]
            if current_landing_time - last_landing_time >= min_time_between_jumps:
                filtered_landing_indices.append(landing_idx)
    
    landing_indices = np.array(filtered_landing_indices)
    
    # Print yaw at each landing (when all 4 legs touch)
    print("\n=== Yaw at Each Landing (All 4 Legs) ===")
    for i, landing_idx in enumerate(landing_indices):
        yaw_rad = robot_orientation[landing_idx, 2]
        yaw_deg = np.degrees(yaw_rad)
        print(f"Jump {i+1} landing: t={time_data[landing_idx]:.2f}s, Yaw = {yaw_deg:.2f}° ({yaw_rad:.3f} rad)")
    '''

'''

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='Quadruped jumping simulation with different motion types')
    parser.add_argument('--motion', 
                       type=str, 
                       choices=['forward', 'lateral_left', 'lateral_right', 'twist_clockwise', 'twist_counterclockwise'],
                       default='forward',
                       help='Type of motion for the quadruped jump')
    args = parser.parse_args()
    
    quadruped_jump(motion=args.motion)


'''


def run_parameter_sweep(param_name='Fx', motion='forward'):
    """Run multiple simulations with varying parameter values and collect displacement data
    
    Args:
        param_name: Parameter to vary ('Fx', 'Fy', 'Fz', 'f0', 'f1')
        motion: Type of motion ('forward', 'lateral_left', etc.)
    """
    
    # Define parameter ranges based on parameter name
    if param_name == 'Fx':
        param_values = np.arange(100, 150, 10)  # 0, 10, 20, ..., 100
    elif param_name == 'Fy':
        param_values = np.arange(0, 110, 10)  # 0, 10, 20, ..., 100
    elif param_name == 'Fz':
        param_values = np.arange(80, 200, 10)  # 80, 90, 100, ..., 200
    elif param_name == 'f0':
        param_values = np.arange(1, 2.75, 0.25)  # 0.5, 0.75, 1.0, ..., 3.25
    elif param_name == 'f1':
        param_values = np.arange(0.2, 3.2, 0.2)  # 0.2, 0.4, 0.6, ..., 2.0
    else:
        raise ValueError(f"Unknown parameter: {param_name}")
    
    # Arrays to store results
    results = {
        'param_name': param_name,
        'param_values': [],
        'forward_displacement': [],
        'lateral_displacement': [],
        'yaw_change': []
    }
    
    # Run simulation for each parameter value
    for param_value in param_values:
        print(f"\n{'='*60}")
        print(f"Running simulation with {param_name} = {param_value:.2f}")
        print(f"{'='*60}")
        
        # Run simulation and get results
        forward_disp, lateral_disp, yaw_change = quadruped_jump_sweep(
            param_name=param_name, 
            param_value=param_value,
            motion=motion
        )
        
        # Store results
        results['param_values'].append(param_value)
        results['forward_displacement'].append(forward_disp)
        results['lateral_displacement'].append(lateral_disp)
        results['yaw_change'].append(yaw_change)
    
    # Print summary
    print("\n" + "="*60)
    print("PARAMETER SWEEP RESULTS")
    print("="*60)
    print(f"{param_name:<15} {'Forward X (m)':<15} {'Lateral Y (m)':<15} {'Yaw Change (°)':<15}")
    print("-"*60)
    for i in range(len(results['param_values'])):
        print(f"{results['param_values'][i]:<15.2f} {results['forward_displacement'][i]:<15.3f} "
              f"{results['lateral_displacement'][i]:<15.3f} {results['yaw_change'][i]:<15.2f}")
    
    # Plot results
    plot_parameter_sweep(results)
    
    return results


def quadruped_jump_sweep(param_name='Fx', param_value=100, motion='forward'):
    """Modified quadruped_jump that returns displacement values instead of plotting"""
    
    # Initialize simulation
    sim_options = SimulationOptions(
        on_rack=False,
        render=False,
        record_video=False,
        tracking_camera=True,
    )
    simulator = QuadSimulator(sim_options)

    # Controller parameters
    Kp = np.array([500.0, 500.0, 300.0])
    Kd = np.array([40.0, 40.0, 30.0])
    Kvmc = 50
    foot_height = 0.15
    hip_length = 0.0838

    # Default force profile
    default_params = {'f0': 1.5, 'f1': 1, 'Fx': 50, 'Fy': 0, 'Fz': 100}
    default_params[param_name] = param_value

    # Adjust for motion type
    if motion == 'forward':
        default_params.update({'Fx': 50, 'Fy': 0, 'Fz': 100})
    elif motion == 'lateral_left':
        default_params.update({'f0': 4, 'f1': 0.9, 'Fx': 0, 'Fy': 50, 'Fz': 80})
    elif motion == 'lateral_right':
        default_params.update({'Fx': 0, 'Fy': -50, 'Fz': 80})
    elif motion in ['twist_clockwise', 'twist_counterclockwise']:
        default_params.update({'Fx': 0, 'Fy': 50, 'Fz': 100})

    # Override swept param again just in case
    default_params[param_name] = param_value

    # Create force profile
    force_profile = FootForceProfile(**default_params)

    # Simulation time
    n_jumps = 25
    jump_duration = force_profile.impulse_duration() + force_profile.idle_duration()
    total_time = (n_jumps + 0.5) * jump_duration
    n_steps = int(total_time / sim_options.timestep)

    # Data collection
    robot_position, robot_orientation = [], []
    time_data, phase_data, force_data, contacts_data = [], [], [], []
    current_time = 0.0

    # MAIN LOOP
    for step in range(n_steps):
        if not simulator.is_connected():
            break

        # Step force profile
        force_profile.step(sim_options.timestep)
        current_time += sim_options.timestep

        # Log data safely
        time_data.append(current_time)
        phase_data.append(force_profile.phase())
        force_data.append(force_profile.force().copy())

        if simulator.is_connected():
            robot_position.append(simulator.get_base_position())
            robot_orientation.append(simulator.get_base_orientation_roll_pitch_yaw())
            contacts_data.append(np.any(simulator.get_foot_contacts()))
        else:
            break

        # Compute torques
        tau = np.zeros(N_JOINTS * N_LEGS)
        tau += nominal_position(simulator, Kp, Kd, foot_height, hip_length)
        tau += apply_force_profile(simulator, force_profile, motion)
        tau += gravity_compensation(simulator)

        if np.any(simulator.get_foot_contacts()):
            tau += virtual_model(simulator, Kvmc)

        simulator.set_motor_targets(tau)
        simulator.step()

    # Close sim AFTER all data collected
    simulator.close()

    # Convert data to numpy arrays
    robot_position = np.array(robot_position)
    robot_orientation = np.array(robot_orientation)
    time_data = np.array(time_data)

    if len(robot_position) == 0:
        raise RuntimeError("Simulation returned no position data — check if PyBullet initialized properly.")

    # Compute metrics based on motion type
    initial_position = robot_position[0]
    final_position = robot_position[-1]
    
    if motion in ['twist_clockwise', 'twist_counterclockwise']:
        # For twist: distance from center AFTER all jumps (using final position)
        distance_from_center = np.sqrt(final_position[0]**2 + final_position[1]**2)
        yaw_first_jump = calculate_first_jump_yaw(time_data, robot_orientation, force_profile)
        
        print(f"\n=== Twist Motion Results ===")
        print(f"Final position: ({final_position[0]:.3f}, {final_position[1]:.3f}) m")
        print(f"Distance from center after all jumps: {distance_from_center:.3f} m")
        
        forward_distance = distance_from_center  # Repurpose this field
        lateral_distance = yaw_first_jump  # Repurpose this field
        yaw_change = np.degrees(robot_orientation[-1, 2] - robot_orientation[0, 2])  # Total yaw
    else:
        # Standard displacement for forward/lateral
        forward_distance = final_position[0] - initial_position[0]
        lateral_distance = final_position[1] - initial_position[1]
        yaw_change = np.degrees(robot_orientation[-1, 2] - robot_orientation[0, 2])

    # Compute stability score
    stability_score = calculate_stability_score(time_data, robot_orientation, robot_position, force_profile, motion)

    return (
        forward_distance,
        lateral_distance,
        yaw_change,
        stability_score,
        time_data,
        phase_data,
        force_data,
        contacts_data,
        robot_position,
        robot_orientation,
        force_profile
    )


def calculate_first_jump_yaw(time_data, robot_orientation, force_profile):
    """Calculate yaw change during the first jump only
    
    Args:
        time_data: Array of time values
        robot_orientation: Array of robot orientations [roll, pitch, yaw]
        force_profile: FootForceProfile object
    
    Returns:
        Yaw change in degrees for the first jump
    """
    jump_duration = force_profile.impulse_duration() + force_profile.idle_duration()
    jump_duration  = 1.5 * jump_duration  

     # Find indices for first jump (from start to end of first jump cycle) # Find indices for first jump (from start to end of first jump cycle) # Find indices for first jump (from start to end of first jump cycle)
    # Find indices for first jump (from start to end of first jump cycle)
    first_jump_end_idx = np.where(time_data >= jump_duration)[0]
    
    if len(first_jump_end_idx) == 0:
        # If simulation didn't complete first jump, use all data
        first_jump_end_idx = len(robot_orientation) - 1
    else:
        first_jump_end_idx = first_jump_end_idx[0]
    
    # Yaw at start and end of first jump
    yaw_start = robot_orientation[0, 2]
    yaw_end = robot_orientation[first_jump_end_idx, 2]
    
    # Calculate yaw change (unwrap to handle discontinuities)
    yaw_change = np.degrees(yaw_end - yaw_start)
    
    print(f"First jump yaw change: {yaw_change:.2f}° (from t=0 to t={time_data[first_jump_end_idx]:.2f}s)")
    
    return yaw_change


def calculate_stability_score(time_data, robot_orientation, robot_position, force_profile, motion):
    """
    Calculate stability score based on motion type.
    
    For twist motions: Prioritize positional stability (drift) and consistency 
    of the yaw change per jump, ignoring the magnitude of the rotation achieved.
    """
    roll = robot_orientation[:, 0]
    pitch = robot_orientation[:, 1]
    yaw = robot_orientation[:, 2]
    
    if motion in ['twist_clockwise', 'twist_counterclockwise']:
        
        # 1. Final positional drift from origin (STABLE POSITION METRIC)
        final_position_xy = robot_position[-1, :2]
        final_drift = np.sqrt(np.sum(final_position_xy**2))
        
        # 2. Average drift throughout simulation (STABLE POSITION METRIC)
        positions_xy = robot_position[:, :2]
        distances_from_origin = np.sqrt(np.sum(positions_xy**2, axis=1))
        avg_drift = np.mean(distances_from_origin)
        
# 3. Yaw consistency (CONSISTENCY METRIC)
        jump_duration = force_profile.impulse_duration() + force_profile.idle_duration()
        jump_duration = jump_duration * 1.5
        n_jumps = int(time_data[-1] / jump_duration)
        
        # -----------------------------
        # 🚩 CRITICAL FIX: UNWRAP YAW DATA 🚩
        # This converts the raw yaw from (-pi, pi) to a continuous signal, 
        # so the standard deviation reflects true rate inconsistency, not wrap-arounds.
        # -----------------------------
        yaw_unwrapped = np.unwrap(yaw)
        
        yaw_per_jump = []
        for jump_num in range(n_jumps):
            t_start = jump_num * jump_duration
            t_end = (jump_num + 1) * jump_duration
            jump_indices = np.where((time_data >= t_start) & (time_data < t_end))[0]
            
            if len(jump_indices) > 1:
                # Use the UNWRAPPED yaw for the change calculation
                yaw_change = yaw_unwrapped[jump_indices[-1]] - yaw_unwrapped[jump_indices[0]]
                # Use the absolute change (we only care about magnitude consistency)
                yaw_per_jump.append(np.abs(yaw_change))
        
        yaw_per_jump_abs = np.array(yaw_per_jump)
        
        # Standard deviation of yaw per jump (in radians)
        yaw_std = np.std(yaw_per_jump_abs) if len(yaw_per_jump_abs) > 0 else 0
        yaw_avg_abs = np.mean(yaw_per_jump_abs) if len(yaw_per_jump_abs) > 0 else 0
        
        # 4. Roll/pitch stability (ORIENTATION STABILITY METRIC)
        sigma_roll = np.std(roll)
        sigma_pitch = np.std(pitch)

        # Combined stability score
        final_drift_penalty = final_drift        # meters (Position Stability)
        avg_drift_penalty = avg_drift            # meters (Position Stability)
        yaw_inconsistency_penalty = yaw_std      # radians std dev (Consistency)
        orientation_penalty = sigma_roll + sigma_pitch # radians std dev (Orientation Stability)
        
        # Final weights prioritize positional stability (drift)
        stability = 1.0 / (1.0 + 
                   1*avg_drift_penalty +
                   0.2*final_drift_penalty +
                   0.2*yaw_inconsistency_penalty +
                   0.5*orientation_penalty)
        
        print("\n=== Twist Stability Analysis (Consistency & Position Focus) ===")
        print(f"Final drift from origin: {final_drift:.4f} m")
        print(f"Average drift during simulation: {avg_drift:.4f} m")
        print(f"Avg |Yaw change| per jump: {np.degrees(yaw_avg_abs):.2f}°")
        print(f"Yaw consistency (std dev): {np.degrees(yaw_std):.2f}°")
        print(f"σ_roll  = {sigma_roll:.4f} rad")
        print(f"σ_pitch = {sigma_pitch:.4f} rad")
        print(f"Stability score: {stability:.4f}\n")
        print(f"YAWWWW = {yaw_avg_abs:.4f}\n")
    elif motion in ["lateral_rigth", "lateral_left"]:
        sigma_roll = np.sqrt(np.mean(roll**2))
        sigma_pitch = np.sqrt(np.mean(pitch**2))
        sigma_yaw = np.sqrt(np.mean(yaw**2))

       
        roll_weight = 0.5
        pitch_weight = 1.0
        yaw_weight = 1.0

        stability = 1.0 / (1.0 + roll_weight * sigma_roll + pitch_weight * sigma_pitch + yaw_weight * sigma_yaw)

        print("\n=== Lateral Stability Analysis ===")
        print(f"σ_roll  = {sigma_roll:.4f} rad (weighted x{roll_weight})")
        print(f"σ_pitch = {sigma_pitch:.4f} rad (weighted x{pitch_weight})")
        print(f"σ_yaw   = {sigma_yaw:.4f} rad (weighted x{yaw_weight})")
        print(f"Stability = {stability:.4f}\n")
        
    else:
        # For forward/lateral: standard stability based on roll/pitch
        sigma_roll = np.sqrt(np.mean(roll**2))
        sigma_pitch = np.sqrt(np.mean(pitch**2))
        sigma_yaw = np.sqrt(np.mean(yaw**2))
        
        stability = 1.0 / (1.0 + sigma_pitch + sigma_roll + sigma_yaw)
        
        print("\n=== Stability Analysis ===")
        print(f"σ_roll  = {sigma_roll:.4f} rad")
        print(f"σ_pitch = {sigma_pitch:.4f} rad")
        print(f"σ_yaw   = {sigma_yaw:.4f} rad")
        print(f"Stability = {stability:.4f}\n")

    
    return stability


def run_parameter_sweep(param_name='Fx', motion='forward'):
    """Run multiple simulations with varying parameter values and collect displacement data
    
    Args:
        param_name: Parameter to vary ('Fx', 'Fy', 'Fz', 'f0', 'f1')
        motion: Type of motion ('forward', 'lateral_left', etc.)
    """
    
    # Define parameter ranges based on parameter name
    if param_name == 'Fx':
        param_values = np.arange(100, 200, 10)
    elif param_name == 'Fy':
        param_values = np.arange(50, 190, 10)
    elif param_name == 'Fz':
        param_values = np.arange(80, 145, 5)
    elif param_name == 'f0':
        param_values = np.arange(1, 8, 0.5)
    elif param_name == 'f1':
        param_values = np.arange(0.8, 1.7, 0.1)
    else:
        raise ValueError(f"Unknown parameter: {param_name}")
    
    # Arrays to store results
    results = {
        'param_name': param_name,
        'motion': motion,
        'param_values': [],
        'forward_displacement': [],  # For twist: distance from center
        'lateral_displacement': [],  # For twist: first jump yaw
        'yaw_change': [],
        'stability_score': []
    }
    
    # Run simulation for each parameter value
    for param_value in param_values:
        print(f"\n{'='*60}")
        print(f"Running simulation with {param_name} = {param_value:.2f} ")
        print(f"{'='*60}")
        
        # Run simulation and get results
        (forward_disp, lateral_disp, yaw_change, stability,
         time_data, phase_data, force_data, contacts_data,
         robot_position, robot_orientation, force_profile) = quadruped_jump_sweep(
            param_name=param_name, 
            param_value=param_value,
            motion=motion
        )
        
        # Store results
        results['param_values'].append(param_value)
        results['forward_displacement'].append(forward_disp)
        results['lateral_displacement'].append(lateral_disp)
        results['yaw_change'].append(yaw_change)
        results['stability_score'].append(stability)
    
    # Print summary
    print("\n" + "="*60)
    print("PARAMETER SWEEP RESULTS")
    print("="*60)
    
    if motion in ['twist_clockwise', 'twist_counterclockwise']:
        print(f"{param_name:<15} {'Drift (m)':<15} {'1st Yaw(°)':<15} {'Total Yaw(°)':<15} {'Stability':<15}")
    else:
        print(f"{param_name:<15} {'Forward X (m)':<15} {'Lateral Y (m)':<15} {'Yaw (°)':<15} {'Stability':<15}")
    
    print("-"*75)
    for i in range(len(results['param_values'])):
        print(f"{results['param_values'][i]:<15.2f} {results['forward_displacement'][i]:<15.3f} "
              f"{results['lateral_displacement'][i]:<15.3f} {results['yaw_change'][i]:<15.2f} "
              f"{results['stability_score'][i]:<15.4f}")
    
    # Plot results
    plot_parameter_sweep(results)
    
    return results


def plot_parameter_sweep(results):
    """Plot the results of parameter sweep"""
    param_name = results['param_name']
    motion = results['motion']
    param_values = results['param_values']
    
    fig, axes = plt.subplots(2, 1, figsize=(6, 5), sharex=True, constrained_layout=True)
    
    # Plot 1: Displacement
    ax1 = axes[0]
    if motion in ['twist_clockwise', 'twist_counterclockwise']:
        ax1.plot(param_values, results['forward_displacement'], 'o-b', linewidth=2, markersize=6, label='Drift from Center')
        
        ax1.plot(param_values, results['stability_score'], 'o-m', linewidth=2, markersize=6, label='stability')
        ax1.set_ylabel('Stability / Drift (m) ', fontsize=10)
    else:
        ax1.plot(param_values, results['forward_displacement'], 'o-b', linewidth=2, markersize=6, label='Forward (X)')
        ax1.plot(param_values, results['lateral_displacement'], 'o-r', linewidth=2, markersize=6, label='Lateral (Y)')
        ax1.set_ylabel('Displacement (m)', fontsize=10)
    
    ax1.set_title(f'Performance vs {param_name}', fontsize=11)
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8, loc='best')
    
    # Plot 2: Stability
    ax2 = axes[1]
    if motion in ['twist_clockwise', 'twist_counterclockwise']:
        ax2.plot(param_values, results['lateral_displacement'], 'o-r', linewidth=2, markersize=6, label='1st Jump Yaw (°)')
        ax2.set_xlabel(f'{param_name}', fontsize=10)
        ax2.set_ylabel('Yaw', fontsize=10)
    else:
        ax2.plot(param_values, results['stability_score'], 'o-m', linewidth=2, markersize=6)
        ax2.set_xlabel(f'{param_name}', fontsize=10)
        ax2.set_ylabel('Stability', fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout(pad=0.8, h_pad=0.5)
    
    image_dir = 'images'
    if not os.path.exists(image_dir):
        os.makedirs(image_dir)
    plt.savefig(os.path.join(image_dir, f'parameter_sweep_{param_name}_{motion}.png'), dpi=150)
    print(f"\nParameter sweep plot saved as 'images/parameter_sweep_{param_name}_{motion}.png'")
    plt.show()
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Quadruped jumping simulation with parameter sweep')
    parser.add_argument('--motion', 
                       type=str, 
                       choices=['forward', 'lateral_left', 'lateral_right', 'twist_clockwise', 'twist_counterclockwise'],
                       default='forward',
                       help='Type of motion for the quadruped jump')
    parser.add_argument('--sweep', 
                       action='store_true',
                       help='Run parameter sweep instead of single simulation')
    parser.add_argument('--param',
                       type=str,
                       choices=['Fx', 'Fy', 'Fz', 'f0', 'f1'],
                       default='Fx',
                       help='Parameter to sweep (Fx, Fy, Fz, f0, f1)')
    args = parser.parse_args()
    
    if args.sweep:
        results = run_parameter_sweep(param_name=args.param, motion=args.motion)
    else:
        quadruped_jump(motion=args.motion)