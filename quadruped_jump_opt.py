import optuna
import numpy as np
import argparse
import matplotlib.pyplot as plt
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

def quadruped_jump_optimization(motion: str = 'forward', n_trials: int = 50, seed: int = 42):
    """
    Optimize quadruped hopping controller with enhanced objective function.
    
    Strategy:
    1. Optimize force profile parameters (Fx, Fz) for forward propulsion
    2. Optimize timing parameters (f0, f1) for jump dynamics
    3. Maximize forward speed while penalizing instability
    4. Use multiple phases: exploration -> refinement
    """
    # Initialize simulation
    sim_options = SimulationOptions(
        on_rack=False,
        render=False,
        record_video=True,
        tracking_camera=True,
    )
    simulator = QuadSimulator(sim_options)

    # Create a maximization problem
    objective = partial(evaluate_jumping, simulator=simulator, motion=motion)
    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(
        study_name=f"Quadruped Hopping Speed Optimization (seed={seed})",
        sampler=sampler,
        direction="maximize",
    )

    # Run the optimization
    print(f"\n{'='*60}")
    print(f"Starting optimization with {n_trials} trials (seed={seed})")
    print(f"{'='*60}\n")
    
    study.optimize(objective, n_trials=n_trials)

    # Close the simulation
    simulator.close()

    # Log the results
    print(f"\n{'='*60}")
    print("OPTIMIZATION RESULTS")
    print(f"{'='*60}")
    print(f"Best objective value: {study.best_value:.4f}")
    print(f"Best parameters:")
    for param, value in study.best_params.items():
        print(f"  {param}: {value:.4f}")
    print(f"{'='*60}\n")

    # Analyze top trials
    trials = sorted(study.get_trials(), key=lambda t: t.value if t.value is not None else -np.inf, reverse=True)
    print("Top 5 Trials:")
    print(f"{'Trial':<8} {'Value':<10} {'Fx':<10} {'Fz':<10} {'f0':<10} {'f1':<10}")
    print("-" * 60)
    for i, trial in enumerate(trials[:5]):
        if trial.value is not None:
            print(f"{trial.number:<8} {trial.value:<10.4f} "
                  f"{trial.params.get('Fx', 0):<10.4f} "
                  f"{trial.params.get('Fz', 0):<10.4f} "
                  f"{trial.params.get('f0', 0):<10.4f} "
                  f"{trial.params.get('f1', 0):<10.4f}")
    
    return study


def plot_optimization_results(study: optuna.Study, save_path: str = "optimization_results.png"):
    """
    Minimal clean plot: Force and Timing parameter spaces only.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    trials = [t for t in study.get_trials() if t.value is not None]
    if not trials:
        print("No valid trials to plot.")
        return

    fx = [t.params.get("Fx", np.nan) for t in trials]
    fz = [t.params.get("Fz", np.nan) for t in trials]
    f0 = [t.params.get("f0", np.nan) for t in trials]
    f1 = [t.params.get("f1", np.nan) for t in trials]
    values = [t.value for t in trials]

    best = study.best_trial

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    plt.subplots_adjust(wspace=0.3, top=0.88)

    # ---- Force space ----
    sc1 = axes[0].scatter(fx, fz, c=values, cmap="viridis", s=80, alpha=0.8, edgecolors="black", linewidths=0.5)
    axes[0].scatter(best.params["Fx"], best.params["Fz"], c="gold", s=250, marker="*", edgecolors="darkred", linewidths=2, label="Best")
    axes[0].set_xlabel("Fx [N]", fontsize=13, fontweight="bold")
    axes[0].set_ylabel("Fz [N]", fontsize=13, fontweight="bold")
    axes[0].set_title("Force Parameter Space", fontsize=15, fontweight="bold", pad=10)
    axes[0].grid(True, alpha=0.3, linestyle=":")
    cbar1 = plt.colorbar(sc1, ax=axes[0])
    cbar1.set_label("Objective Value", fontsize=12)

    # ---- Timing space ----
    sc2 = axes[1].scatter(f0, f1, c=values, cmap="viridis", s=80, alpha=0.8, edgecolors="black", linewidths=0.5)
    axes[1].scatter(best.params["f0"], best.params["f1"], c="gold", s=250, marker="*", edgecolors="darkred", linewidths=2, label="Best")
    axes[1].set_xlabel("f0 [Hz]", fontsize=13, fontweight="bold")
    axes[1].set_ylabel("f1 [Hz]", fontsize=13, fontweight="bold")
    axes[1].set_title("Timing Parameter Space", fontsize=15, fontweight="bold", pad=10)
    axes[1].grid(True, alpha=0.3, linestyle=":")
    cbar2 = plt.colorbar(sc2, ax=axes[1])
    cbar2.set_label("Objective Value", fontsize=12)

    for ax in axes:
        ax.legend(fontsize=10, framealpha=0.9)
        ax.tick_params(labelsize=10)

    fig.suptitle("Quadruped Jump Optimization Results", fontsize=17, fontweight="bold")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"✅ Saved cleaned plot to: {save_path}")
    plt.show()



def evaluate_jumping(trial: Trial, simulator: QuadSimulator, motion: str) -> float:
    """
    Evaluate the hopping controller with optimization variables.
    
    Objective: Maximize forward speed while maintaining stability
    """
    # Fixed control gains (tuned empirically)
    Kp = np.array([500.0, 500.0, 300.0])
    Kd = np.array([40.0, 40.0, 30.0])
    Kvmc = 50
    foot_height = 0.15
    hip_length = 0.0838

    # Optimization variables
    if motion == 'forward':
        # Force magnitudes: balance between height and forward thrust
        Fx_variable = trial.suggest_float(name="Fx", low=30.0, high=80.0)
        Fz_variable = trial.suggest_float(name="Fz", low=80.0, high=130.0)
        
        # Timing parameters: control jump frequency and duty cycle
        f0_variable = trial.suggest_float(name="f0", low=1.0, high=2.5)
        f1_variable = trial.suggest_float(name="f1", low=0.5, high=1.5)
        
        force_profile = FootForceProfile(
            f0=f0_variable, 
            f1=f1_variable, 
            Fx=Fx_variable, 
            Fy=0, 
            Fz=Fz_variable
        )
    else:
        raise ValueError(f"Unknown motion type: {motion}")

    # Reset the simulation
    simulator.reset()
    sim_options = simulator.options

    # Simulate more jumps for better evaluation
    n_jumps = 15
    jump_duration = force_profile.impulse_duration() + force_profile.idle_duration()
    n_steps = int(n_jumps * jump_duration / sim_options.timestep)

    # Data collection
    robot_position = []
    robot_orientation = []
    robot_velocity = []
    contact_times = []
    
    prev_position = simulator.get_base_position()

    for step in range(n_steps):
        # Step the oscillator
        force_profile.step(sim_options.timestep)

        # Record data
        curr_position = simulator.get_base_position()
        robot_position.append(curr_position)
        robot_orientation.append(simulator.get_base_orientation_roll_pitch_yaw())
        
        # Compute velocity
        velocity = (curr_position - prev_position) / sim_options.timestep
        robot_velocity.append(velocity)
        prev_position = curr_position
        
        # Record contact
        on_ground = np.any(simulator.get_foot_contacts())
        contact_times.append(on_ground)

        # Compute torques
        tau = np.zeros(N_JOINTS * N_LEGS)
        tau += nominal_position(simulator, Kp, Kd, foot_height, hip_length)
        tau += apply_force_profile(simulator, force_profile, motion)
        tau += gravity_compensation(simulator)

        if on_ground:
            tau += virtual_model(simulator, Kvmc)

        # Step simulation
        simulator.set_motor_targets(tau)
        simulator.step()

    # Convert to numpy arrays
    robot_position = np.array(robot_position)
    robot_orientation = np.array(robot_orientation)
    robot_velocity = np.array(robot_velocity)

    # Compute metrics
    if motion == 'forward':
        # Primary objective: forward distance and average speed
        forward_distance = robot_position[-1, 0] - robot_position[0, 0]
        total_time = n_steps * sim_options.timestep
        avg_forward_speed = forward_distance / total_time
        
        # Stability penalties
        lateral_deviation = np.std(robot_position[:, 1])
        height_variation = np.std(robot_position[:, 2])
        roll_std = np.std(robot_orientation[:, 0])
        pitch_std = np.std(robot_orientation[:, 1])
        yaw_std = np.std(robot_orientation[:, 2])
        
        # Failure conditions
        min_height = np.min(robot_position[:, 2])
        fell = min_height < 0.05  # Robot fell if height < 5cm
        tipped = np.max(np.abs(robot_orientation[:, 0])) > 0.8 or np.max(np.abs(robot_orientation[:, 1])) > 0.8
        
        # Velocity consistency (prefer steady hopping)
        forward_vel_std = np.std(robot_velocity[:, 0])
        
        # Print trial info
        print(f"Trial {trial.number:3d}: "
              f"Speed={avg_forward_speed:.3f}m/s, "
              f"Dist={forward_distance:.3f}m, "
              f"LatStd={lateral_deviation:.3f}, "
              f"Fell={fell}, Tipped={tipped}")

        # Objective function: maximize speed while penalizing instability
        objective = avg_forward_speed * 10.0  # Scale up speed reward
        objective -= 3.0 * lateral_deviation  # Penalize lateral drift
        objective -= 2.0 * height_variation  # Penalize height inconsistency
        objective -= 1.0 * (roll_std + pitch_std)  # Penalize orientation instability
        objective -= 0.5 * yaw_std  # Minor penalty for yaw drift
        objective -= 1.0 * forward_vel_std  # Penalize speed variations
        objective -= 20.0 * fell  # Heavy penalty for falling
        objective -= 15.0 * tipped  # Heavy penalty for tipping over
        
        return objective
    else:
        raise ValueError(f"Unknown motion type: {motion}")


def test_best_controller(best_params: dict, motion: str = 'forward', record: bool = True):
    """
    Test the best controller found and optionally record a video.
    """
    print(f"\n{'='*60}")
    print("TESTING BEST CONTROLLER")
    print(f"{'='*60}")
    print(f"Parameters: {best_params}")
    print(f"{'='*60}\n")
    
    sim_options = SimulationOptions(
        on_rack=False,
        render=True,
        record_video=record,
        tracking_camera=True,
    )
    simulator = QuadSimulator(sim_options)

    # Controller parameters
    Kp = np.array([500.0, 500.0, 300.0])
    Kd = np.array([40.0, 40.0, 30.0])
    Kvmc = 50
    foot_height = 0.15
    hip_length = 0.0838

    # Best force profile
    force_profile = FootForceProfile(
        f0=best_params['f0'],
        f1=best_params['f1'],
        Fx=best_params['Fx'],
        Fy=0,
        Fz=best_params['Fz']
    )

    # Reset and run
    simulator.reset()
    sim_options = simulator.options

    n_jumps = 30
    jump_duration = force_profile.impulse_duration() + force_profile.idle_duration()
    n_steps = int(n_jumps * jump_duration / sim_options.timestep)

    robot_position = []
    start_pos = simulator.get_base_position()

    for step in range(n_steps):
        force_profile.step(sim_options.timestep)
        robot_position.append(simulator.get_base_position())

        tau = np.zeros(N_JOINTS * N_LEGS)
        tau += nominal_position(simulator, Kp, Kd, foot_height, hip_length)
        tau += apply_force_profile(simulator, force_profile, motion)
        tau += gravity_compensation(simulator)

        on_ground = np.any(simulator.get_foot_contacts())
        if on_ground:
            tau += virtual_model(simulator, Kvmc)

        simulator.set_motor_targets(tau)
        simulator.step()

    robot_position = np.array(robot_position)
    final_pos = robot_position[-1]
    
    distance = final_pos[0] - start_pos[0]
    time = n_steps * sim_options.timestep
    speed = distance / time
    
    print(f"\nFinal Performance:")
    print(f"  Distance: {distance:.3f} m")
    print(f"  Time: {time:.3f} s")
    print(f"  Average Speed: {speed:.3f} m/s")
    print(f"{'='*60}\n")

    simulator.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Quadruped jumping optimization')
    parser.add_argument('--motion', type=str, default='forward',
                       choices=['forward', 'lateral_left', 'lateral_right', 
                               'twist_clockwise', 'twist_counterclockwise'],
                       help='Type of motion')
    parser.add_argument('--trials', type=int, default=50,
                       help='Number of optimization trials')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    parser.add_argument('--test', action='store_true',
                       help='Test best controller after optimization')
    parser.add_argument('--record', action='store_true',
                       help='Record video when testing')
    parser.add_argument('--plot', action='store_true',
                       help='Generate optimization results plot')
    parser.add_argument('--plot_path', type=str, default='optimization_results.png',
                       help='Path to save the plot')
    
    args = parser.parse_args()
    
    # Run optimization
    study = quadruped_jump_optimization(
        motion=args.motion, 
        n_trials=args.trials,
        seed=args.seed
    )
    
    # Generate plots
    if args.plot:
        plot_optimization_results(study, save_path=args.plot_path)
    
    # Optionally test and record
    if args.test:
        test_best_controller(
            best_params=study.best_params,
            motion=args.motion,
            record=args.record
        )
    
    # Print summary statistics
    print("\n" + "="*60)
    print("OPTIMIZATION SUMMARY")
    print("="*60)
    successful_trials = [t for t in study.get_trials() if t.value is not None and t.value > 0]
    if successful_trials:
        values = [t.value for t in successful_trials]
        print(f"Successful trials: {len(successful_trials)}/{len(study.get_trials())}")
        print(f"Mean objective: {np.mean(values):.4f}")
        print(f"Std objective: {np.std(values):.4f}")
        print(f"Best improvement: {(study.best_value / np.mean(values) - 1) * 100:.1f}% above mean")
    print("="*60)