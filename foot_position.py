import numpy as np
import matplotlib.pyplot as plt
import os
import argparse
from env.simulation import QuadSimulator, SimulationOptions
from quadruped_jump import nominal_position, apply_force_profile, gravity_compensation, virtual_model
from profiles import FootForceProfile

N_LEGS = 4
N_JOINTS = 3

def test_foot_height():
    foot_heights = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]

    results = {
        'foot_height': [],
        'max_height': [],
        'forward_distance': [],
        'lateral_deviation': [],
        'stability_score': [],
        'avg_pitch': [],
        'avg_roll': []
    }

    for foot_height in foot_heights:
        print(f"\n{'='*50}")
        print(f"Testing foot_height = {foot_height}m")
        print(f"{'='*50}")


        # Initialize simulation
        sim_options = SimulationOptions(
            on_rack=False,
            render=False,  
            record_video=False,
            tracking_camera=True,
        )
        simulator = QuadSimulator(sim_options)

        Kp = np.array([400.0, 400.0, 400.0])
        Kd = np.array([8.0, 8.0, 8.0])
        Kd_joint = np.array([0.8, 0.8, 0.8])
        Kvmc = 200.0
        hip_length = 0.0838 # simulator.config["link_length_hip"] = 0.0838

        # Force profile for forward jumping
        force_profile = FootForceProfile(f0=1.5, f1=0.5, Fx=100, Fy=0, Fz=200)

        # Simulation parameters
        n_jumps = 10
        jump_duration = force_profile.impulse_duration() + force_profile.idle_duration()
        n_steps = int((n_jumps * jump_duration  + 0.5) / sim_options.timestep)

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
            tau += nominal_position(simulator, Kp, Kd, Kd_joint, foot_height, hip_length)
            tau += apply_force_profile(simulator, force_profile, 'forward')
            tau += gravity_compensation(simulator)
        

            on_ground = np.all(simulator.get_foot_contacts())
            if on_ground:
                tau += virtual_model(simulator, Kvmc)
            
            simulator.set_motor_targets(tau)
            simulator.step()
        
        simulator.close()

        positions = np.array(positions)
        orientations = np.array(orientations)  # [roll, pitch, yaw]

        max_height = np.max(positions[:, 2])
        forward_distance = positions[-1, 0] - positions[0, 0]
        lateral_deviation = np.std(positions[:, 1])  # Y-axis stability

        pitch_std = np.std(orientations[:, 1])  # Pitch variation
        roll_std = np.std(orientations[:, 0])   # Roll variation
        yaw_std = np.std(orientations[:, 2])   # Yaw variation
        stability_score = 1.0 / (1.0 + pitch_std + roll_std + yaw_std)

        avg_pitch = np.mean(np.abs(orientations[:, 1]))
        avg_roll = np.mean(np.abs(orientations[:, 0]))

        # Store results
        results['foot_height'].append(foot_height)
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
    
        # Plot results
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    # Plot 1: Forward Distance vs Foot Height
    ax1 = axes[0]
    ax1.plot(results['foot_height'], results['forward_distance'], 'go-', linewidth=2, markersize=8)
    ax1.set_xlabel('Nominal Foot Height (m)', fontsize=12)
    ax1.set_ylabel('Forward Distance (m)', fontsize=12)
    ax1.set_title('Forward Distance vs Center of Mass Height', fontsize=14)
    ax1.grid(True, alpha=0.3)

    # Plot 2: Lateral Deviation vs Foot Height
    ax2 = axes[1]
    ax2.plot(results['foot_height'], results['lateral_deviation'], 'bo-', linewidth=2, markersize=8)
    ax2.set_xlabel('Nominal Foot Height (m)', fontsize=12)
    ax2.set_ylabel('Lateral Deviation (m)', fontsize=12)
    ax2.set_title('Lateral Deviation vs Center of Mass Height', fontsize=14)
    ax2.grid(True, alpha=0.3)

    # Plot 3: Stability Score vs Foot Height
    ax3 = axes[2]
    ax3.plot(results['foot_height'], results['stability_score'], 'ro-', linewidth=2, markersize=8)
    ax3.set_xlabel('Nominal Foot Height (m)', fontsize=12)
    ax3.set_ylabel('Stability Score', fontsize=12)
    ax3.set_title('Stability vs Center of Mass Height', fontsize=14)
    ax3.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('images/nominal_position_analysis.png', dpi=150)
    print("\n\nPlot saved as 'images/nominal_position_analysis.png'")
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
    results = test_foot_height()
    # results = test_hip_length()