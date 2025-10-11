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
    foot_heights = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45]

    results = {
        'foot_height': [],
        'max_height': [],
        'forward_distance': [],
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

        Kp = np.diag([500.0, 500.0, 300.0])
        Kd = np.diag([30.0, 30.0, 20.0])
        Kvcm = 50.0
        hip_length = 0.0838 # simulator.config["link_length_hip"] = 0.0838

        # Force profile for forward jumping
        force_profile = FootForceProfile(f0=2, f1=1, Fx=50, Fy=0, Fz=100)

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
            tau += apply_force_profile(simulator, force_profile, 'forward')
            tau += gravity_compensation(simulator)
        

            on_ground = np.any(simulator.get_foot_contacts())
            if on_ground:
                tau += virtual_model(simulator, Kvcm)
            
            simulator.set_motor_targets(tau)
            simulator.step()
        
        simulator.close()

        positions = np.array(positions)
        orientations = np.array(orientations)  # [roll, pitch, yaw]

        max_height = np.max(positions[:, 2])
        forward_distance = positions[-1, 0] - positions[0, 0]

        pitch_std = np.std(orientations[:, 1])  # Pitch variation
        roll_std = np.std(orientations[:, 0])   # Roll variation
        stability_score = 1.0 / (1.0 + pitch_std + roll_std) 

        avg_pitch = np.mean(np.abs(orientations[:, 1]))
        avg_roll = np.mean(np.abs(orientations[:, 0]))

        # Store results
        results['foot_height'].append(foot_height)
        results['max_height'].append(max_height)
        results['forward_distance'].append(forward_distance)
        results['stability_score'].append(stability_score)
        results['avg_pitch'].append(avg_pitch)
        results['avg_roll'].append(avg_roll)
        
        print(f"Max height: {max_height:.3f}m")
        print(f"Forward distance: {forward_distance:.3f}m")
        print(f"Stability score: {stability_score:.3f}")
        print(f"Avg pitch: {avg_pitch:.3f} rad ({np.rad2deg(avg_pitch):.1f}°)")
        print(f"Avg roll: {avg_roll:.3f} rad ({np.rad2deg(avg_roll):.1f}°)")
    
        # Plot results
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Plot 1: Max Height vs Foot Height
    ax1 = axes[0, 0]
    ax1.plot(results['foot_height'], results['max_height'], 'bo-', linewidth=2, markersize=8)
    ax1.set_xlabel('Nominal Foot Height (m)', fontsize=12)
    ax1.set_ylabel('Max Jump Height (m)', fontsize=12)
    ax1.set_title('Jump Height vs Center of Mass Height', fontsize=14)
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Forward Distance vs Foot Height
    ax2 = axes[0, 1]
    ax2.plot(results['foot_height'], results['forward_distance'], 'go-', linewidth=2, markersize=8)
    ax2.set_xlabel('Nominal Foot Height (m)', fontsize=12)
    ax2.set_ylabel('Forward Distance (m)', fontsize=12)
    ax2.set_title('Forward Distance vs Center of Mass Height', fontsize=14)
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Stability Score vs Foot Height
    ax3 = axes[1, 0]
    ax3.plot(results['foot_height'], results['stability_score'], 'ro-', linewidth=2, markersize=8)
    ax3.set_xlabel('Nominal Foot Height (m)', fontsize=12)
    ax3.set_ylabel('Stability Score', fontsize=12)
    ax3.set_title('Stability vs Center of Mass Height', fontsize=14)
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Orientation Angles vs Foot Height
    ax4 = axes[1, 1]
    ax4.plot(results['foot_height'], np.rad2deg(results['avg_pitch']), 'mo-', 
             linewidth=2, markersize=8, label='Avg Pitch')
    ax4.plot(results['foot_height'], np.rad2deg(results['avg_roll']), 'co-', 
             linewidth=2, markersize=8, label='Avg Roll')
    ax4.set_xlabel('Nominal Foot Height (m)', fontsize=12)
    ax4.set_ylabel('Average Absolute Angle (degrees)', fontsize=12)
    ax4.set_title('Orientation Stability vs Center of Mass Height', fontsize=14)
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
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

def test_hip_length():
    hip_lengths = [0.06, 0.07, 0.0838, 0.10, 0.12, 0.14]
    
    results = {
        'hip_length': [],
        'max_height': [],
        'forward_distance': [],
        'stability_score': [],
        'avg_pitch': [],
        'avg_roll': [],
        'lateral_deviation': []
    }
    
    # Use best foot height from previous analysis
    optimal_foot_height = 0.30

    for hip_length in hip_lengths:
        print(f"\n{'='*50}")
        print(f"Testing hip_length = {hip_length}m")
        print(f"{'='*50}")


        # Initialize simulation
        sim_options = SimulationOptions(
            on_rack=False,
            render=False,  
            record_video=False,
            tracking_camera=True,
        )
        simulator = QuadSimulator(sim_options)

        Kp = np.diag([500.0, 500.0, 300.0])
        Kd = np.diag([30.0, 30.0, 20.0])
        Kvcm = 50.0

        # Force profile for forward jumping
        force_profile = FootForceProfile(f0=2, f1=1, Fx=50, Fy=0, Fz=100)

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
            tau += nominal_position(simulator, Kp, Kd, optimal_foot_height, hip_length)
            tau += apply_force_profile(simulator, force_profile, 'forward')
            tau += gravity_compensation(simulator)
        

            on_ground = np.any(simulator.get_foot_contacts())
            if on_ground:
                tau += virtual_model(simulator, Kvcm)
            
            simulator.set_motor_targets(tau)
            simulator.step()
        
        simulator.close()

                # Analyze results
        positions = np.array(positions)
        orientations = np.array(orientations)  # [roll, pitch, yaw]
        
        max_height = np.max(positions[:, 2])
        forward_distance = positions[-1, 0] - positions[0, 0]
        lateral_deviation = np.std(positions[:, 1])  # Y-axis stability
        
        # Stability metrics
        pitch_std = np.std(orientations[:, 1])  # Pitch variation
        roll_std = np.std(orientations[:, 0])   # Roll variation
        stability_score = 1.0 / (1.0 + pitch_std + roll_std + lateral_deviation)  # Higher is more stable
        
        avg_pitch = np.mean(np.abs(orientations[:, 1]))
        avg_roll = np.mean(np.abs(orientations[:, 0]))
        
        # Store results
        results['hip_length'].append(hip_length)
        results['max_height'].append(max_height)
        results['forward_distance'].append(forward_distance)
        results['stability_score'].append(stability_score)
        results['avg_pitch'].append(avg_pitch)
        results['avg_roll'].append(avg_roll)
        results['lateral_deviation'].append(lateral_deviation)

        print(f"Max height: {max_height:.3f}m")
        print(f"Forward distance: {forward_distance:.3f}m")
        print(f"Lateral deviation: {lateral_deviation:.4f}m")
        print(f"Stability score: {stability_score:.3f}")
        print(f"Avg pitch: {avg_pitch:.3f} rad ({np.rad2deg(avg_pitch):.1f}°)")
        print(f"Avg roll: {avg_roll:.3f} rad ({np.rad2deg(avg_roll):.1f}°)")
    
     # Plot results
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    
    # Plot 1: Max Height vs Hip Length
    ax1 = axes[0, 0]
    ax1.plot(results['hip_length'], results['max_height'], 'bo-', linewidth=2, markersize=8)
    ax1.set_xlabel('Hip Length (m)', fontsize=12)
    ax1.set_ylabel('Max Jump Height (m)', fontsize=12)
    ax1.set_title('Jump Height vs Hip Length', fontsize=14)
    ax1.grid(True, alpha=0.3)
    ax1.axvline(x=0.0838, color='r', linestyle='--', alpha=0.5, label='Default')
    ax1.legend()
    
    # Plot 2: Forward Distance vs Hip Length
    ax2 = axes[0, 1]
    ax2.plot(results['hip_length'], results['forward_distance'], 'go-', linewidth=2, markersize=8)
    ax2.set_xlabel('Hip Length (m)', fontsize=12)
    ax2.set_ylabel('Forward Distance (m)', fontsize=12)
    ax2.set_title('Forward Distance vs Hip Length', fontsize=14)
    ax2.grid(True, alpha=0.3)
    ax2.axvline(x=0.0838, color='r', linestyle='--', alpha=0.5, label='Default')
    ax2.legend()
    
    # Plot 3: Stability Score vs Hip Length
    ax3 = axes[0, 2]
    ax3.plot(results['hip_length'], results['stability_score'], 'ro-', linewidth=2, markersize=8)
    ax3.set_xlabel('Hip Length (m)', fontsize=12)
    ax3.set_ylabel('Stability Score', fontsize=12)
    ax3.set_title('Stability vs Hip Length', fontsize=14)
    ax3.grid(True, alpha=0.3)
    ax3.axvline(x=0.0838, color='r', linestyle='--', alpha=0.5, label='Default')
    ax3.legend()
    
# Plot 4: Lateral Deviation vs Hip Length
    ax4 = axes[1, 0]
    ax4.plot(results['hip_length'], results['lateral_deviation'], 'co-', linewidth=2, markersize=8)
    ax4.set_xlabel('Hip Length (m)', fontsize=12)
    ax4.set_ylabel('Lateral Deviation (m)', fontsize=12)
    ax4.set_title('Y-Axis Stability vs Hip Length', fontsize=14)
    ax4.grid(True, alpha=0.3)
    ax4.axvline(x=0.0838, color='r', linestyle='--', alpha=0.5, label='Default')
    ax4.legend()
    
    # Plot 5: Pitch vs Hip Length
    ax5 = axes[1, 1]
    ax5.plot(results['hip_length'], np.rad2deg(results['avg_pitch']), 'mo-', 
             linewidth=2, markersize=8, label='Avg Pitch')
    ax5.set_xlabel('Hip Length (m)', fontsize=12)
    ax5.set_ylabel('Average Absolute Pitch (degrees)', fontsize=12)
    ax5.set_title('Pitch Stability vs Hip Length', fontsize=14)
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    ax5.axvline(x=0.0838, color='r', linestyle='--', alpha=0.5, label='Default')
    
    # Plot 6: Roll vs Hip Length
    ax6 = axes[1, 2]
    ax6.plot(results['hip_length'], np.rad2deg(results['avg_roll']), 'yo-', 
             linewidth=2, markersize=8, label='Avg Roll')
    ax6.set_xlabel('Hip Length (m)', fontsize=12)
    ax6.set_ylabel('Average Absolute Roll (degrees)', fontsize=12)
    ax6.set_title('Roll Stability vs Hip Length', fontsize=14)
    ax6.legend()
    ax6.grid(True, alpha=0.3)
    ax6.axvline(x=0.0838, color='r', linestyle='--', alpha=0.5, label='Default')
    
    plt.tight_layout()
    plt.savefig('images/hip_length_analysis.png', dpi=150)
    print("\n\nPlot saved as 'images/hip_length_analysis.png'")
    plt.show()
    
    # Print summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    best_distance_idx = np.argmax(results['forward_distance'])
    best_stability_idx = np.argmax(results['stability_score'])
    best_roll_idx = np.argmin(results['avg_roll'])
    
    print(f"\nBest forward distance: {results['forward_distance'][best_distance_idx]:.3f}m")
    print(f"  at hip_length = {results['hip_length'][best_distance_idx]}m")
    
    print(f"\nBest overall stability: {results['stability_score'][best_stability_idx]:.3f}")
    print(f"  at hip_length = {results['hip_length'][best_stability_idx]}m")
    
    print(f"\nBest roll stability: {np.rad2deg(results['avg_roll'][best_roll_idx]):.2f}°")
    print(f"  at hip_length = {results['hip_length'][best_roll_idx]}m")
    
    print(f"\nDefault hip_length (0.0838m) performance:")
    default_idx = results['hip_length'].index(0.0838)
    print(f"  Forward distance: {results['forward_distance'][default_idx]:.3f}m")
    print(f"  Stability score: {results['stability_score'][default_idx]:.3f}")
    print(f"  Lateral deviation: {results['lateral_deviation'][default_idx]:.4f}m")
    
    return results

if __name__== "__main__":
    results = test_hip_length()