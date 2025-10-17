import numpy as np
import matplotlib.pyplot as plt
import os
import argparse
from env.simulation import QuadSimulator, SimulationOptions
from quadruped_jump import nominal_position, apply_force_profile, gravity_compensation, virtual_model
from profiles import FootForceProfile

N_LEGS = 4
N_JOINTS = 3

def test_omni_directional_control(motion: str = 'forward'):

    if motion == 'forward':
        Fxs = [50, 60, 70, 80, 90, 100, 120, 140, 150, 160, 170, 180, 190, 200]
        Fzs = [50, 60, 70, 80, 90, 100, 120, 140, 150, 160, 170, 180, 190, 200]
        f0s = [1, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0, 2.1, 2.2, 2.3]
        f1s = [0.5, 0.6, 0.7, 0.8, 0.9, 1, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8]
        current_test = 'f1'

    elif motion == 'lateral_left':
        force_profile = FootForceProfile(f0=2, f1=0.5, Fx=0, Fy=50, Fz=70)
        # NEEDS TO TUNE
    elif motion == 'lateral_right':
        force_profile = FootForceProfile(f0=2, f1=2, Fx=12, Fy=-50, Fz=100)
    elif motion == 'twist_clockwise' or motion == 'twist_counterclockwise':
        force_profile = FootForceProfile(f0=2, f1=1, Fx=0, Fy=100, Fz=100) 
    else:
        raise ValueError(f"Unknown motion type: {motion}")
    

    results = {
        current_test: [],
        'max_height': [],
        'forward_distance': [],
        'lateral_deviation': [],
        'stability_score': [],
        'avg_pitch': [],
        'avg_roll': []
    }

    for f1 in f1s:
        print(f"\n{'='*50}")
        print(f"Testing {current_test} = {f1}Hz for motion: {motion}")
        print(f"{'='*50}")


        # Initialize simulation
        sim_options = SimulationOptions(
            on_rack=False,
            render=False,  
            record_video=False,
            tracking_camera=True,
        )
        simulator = QuadSimulator(sim_options)

        Kp = np.array([500.0, 500.0, 300.0])
        Kd = np.array([40.0, 40.0, 30.0])
        Kvmc = 50.0
        foot_height = 0.15 # Nominal foot height
        hip_length = 0.0838 # simulator.config["link_length_hip"] = 0.0838

        # Force profile for forward jumping
        force_profile = FootForceProfile(f0=1.7, f1=1, Fx=150, Fy=0, Fz=120)

        # Simulation parameters
        n_jumps = 15
        jump_duration = force_profile.impulse_duration() + force_profile.idle_duration()
        n_steps = int(n_jumps * jump_duration / sim_options.timestep)

        # Data collection
        positions = []
        orientations = []
        contacts = []

        for step in range(n_steps):
            if not simulator.is_connected():
                break

            force_profile.step(sim_options.timestep)

            # Collect data
            positions.append(simulator.get_base_position())
            orientations.append(simulator.get_base_orientation_roll_pitch_yaw())
            contacts.append(simulator.get_foot_contacts())

            tau = np.zeros(N_JOINTS * N_LEGS)
            tau += nominal_position(simulator, Kp, Kd, foot_height, hip_length)
            tau += apply_force_profile(simulator, force_profile, motion=motion)
            tau += gravity_compensation(simulator)
        

            on_ground = np.any(simulator.get_foot_contacts())
            if on_ground:
                tau += virtual_model(simulator, Kvmc)
            
            simulator.set_motor_targets(tau)
            simulator.step()
        
        simulator.close()

        positions = np.array(positions)
        orientations = np.array(orientations)  # [roll, pitch, yaw]

        max_height = np.max(positions[:, 2])
        forward_distance = positions[-1, 0] - positions[0, 0]
        lateral_deviation = positions[-1, 1] - positions[0, 1]

        pitch_std = np.std(orientations[:, 1])  # Pitch variation
        roll_std = np.std(orientations[:, 0])   # Roll variation
        stability_score = 1.0 / (1.0 + pitch_std + roll_std) 

        avg_pitch = np.mean(np.abs(orientations[:, 1]))
        avg_roll = np.mean(np.abs(orientations[:, 0]))

        # Store results
        results[current_test].append(f1)
        results['max_height'].append(max_height)
        results['forward_distance'].append(forward_distance)
        results['lateral_deviation'].append(lateral_deviation)
        results['stability_score'].append(stability_score)
        results['avg_pitch'].append(avg_pitch)
        results['avg_roll'].append(avg_roll)
        
        print(f"Max height: {max_height:.3f}m")
        print(f"Forward distance: {forward_distance:.3f}m")
        print(f"Lateral deviation: {lateral_deviation:.3f}m")
        print(f"Stability score: {stability_score:.3f}")
        print(f"Avg pitch: {avg_pitch:.3f} rad ({np.rad2deg(avg_pitch):.1f}°)")
        print(f"Avg roll: {avg_roll:.3f} rad ({np.rad2deg(avg_roll):.1f}°)")
    
    # Create a single plot with all three metrics
    plt.figure(figsize=(13, 6))

    # Create primary y-axis for Forward Distance and Lateral Deviation
    ax1 = plt.gca()
    line1 = ax1.plot(results[current_test], results['forward_distance'], 'go-', 
                    linewidth=2, markersize=8, label='Forward Distance (m)')
    line2 = ax1.plot(results[current_test], results['lateral_deviation'], 'bo-', 
                    linewidth=2, markersize=8, label='Lateral Deviation (m)')

    ax1.set_xlabel(f'{current_test} [Hz]', fontsize=12)
    ax1.set_ylabel('Distance (m)', fontsize=12, color='black')
    ax1.tick_params(axis='y', labelcolor='black')
    ax1.grid(True, alpha=0.3)

    # Create secondary y-axis for Stability Score
    ax2 = ax1.twinx()
    line3 = ax2.plot(results[current_test], results['stability_score'], 'ro-', 
                    linewidth=2, markersize=8, label='Stability Score')
    ax2.set_ylabel('Stability Score', fontsize=12, color='black')
    ax2.tick_params(axis='y', labelcolor='black')

    # Combine legends from both axes
    lines = line1 + line2 + line3
    labels = [l.get_label() for l in lines]
    ax2.legend(lines, labels, loc='upper left', fontsize=12)

    plt.title(f'Displacement and Stability vs {current_test}', fontsize=14)
    plt.tight_layout()
    plt.savefig(f'images/{motion}_{current_test}_analysis.png', dpi=150)
    print(f"\n\nCombined plot saved as 'images/{motion}_{current_test}_analysis.png'")
    plt.show()
    
    # Print summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    best_height_idx = np.argmax(results['forward_distance'])
    best_stability_idx = np.argmax(results['stability_score'])
    
    print(f"\nBest forward distance: {results['forward_distance'][best_height_idx]:.3f}m")
    print(f"  at foot_height = {results['foot_height'][best_height_idx]}m")
    print(f"\nBest stability: {results['stability_score'][best_stability_idx]:.3f}")
    print(f"  at foot_height = {results['foot_height'][best_stability_idx]}m")

    return results

if __name__== "__main__":

    parser = argparse.ArgumentParser(description='Quadruped jumping simulation with different motion types')
    parser.add_argument('--motion', 
                       type=str, 
                       choices=['forward', 'lateral_left', 'lateral_right', 'twist_clockwise', 'twist_counterclockwise'],
                       default='forward',
                       help='Type of motion for the quadruped jump')
    args = parser.parse_args()

    results = test_omni_directional_control(motion=args.motion)