import numpy as np
import matplotlib.pyplot as plt
from vehicle_model import VehicleDynamics

def test_kinematic_model():
    """
    Test the kinematic bicycle model.
    """
    vehicle = VehicleDynamics()
    dt = 0.01
    time_steps = 1000

    # Store trajectory
    trajectory = []

    for i in range(time_steps):
        # Constant acceleration and steering rate
        accel = 1.0  # m/s^2
        delta_rate = 0.05  # rad/s

        vehicle.kinematic_update(dt, accel, delta_rate)

        state = vehicle.get_state()
        trajectory.append({
            'time': i * dt,
            'x': state['x'],
            'y': state['y'],
            'theta': state['theta'],
            'v': state['v'],
            'delta': state['delta']
        })

    return trajectory

def test_dynamic_model():
    """
    Test the dynamic bicycle model.
    """
    vehicle = VehicleDynamics()
    dt = 0.01
    time_steps = 1000

    # Store trajectory
    trajectory = []

    for i in range(time_steps):
        # Constant longitudinal force and steering rate
        F_x = 1000.0  # N
        delta_rate = 0.05  # rad/s

        vehicle.dynamic_update(dt, F_x, delta_rate)

        state = vehicle.get_state()
        trajectory.append({
            'time': i * dt,
            'x': state['x'],
            'y': state['y'],
            'theta': state['theta'],
            'v': state['v'],
            'delta': state['delta'],
            'v_x': state['v_x'],
            'v_y': state['v_y'],
            'omega': state['omega']
        })

    return trajectory

def plot_trajectories(kin_trajectory, dyn_trajectory):
    """
    Plot the trajectories of both models.
    """
    x_kin = [p['x'] for p in kin_trajectory]
    y_kin = [p['y'] for p in kin_trajectory]

    x_dyn = [p['x'] for p in dyn_trajectory]
    y_dyn = [p['y'] for p in dyn_trajectory]

    plt.figure(figsize=(10, 6))
    plt.plot(x_kin, y_kin, 'b-', label='Kinematic Model', linewidth=2)
    plt.plot(x_dyn, y_dyn, 'r--', label='Dynamic Model', linewidth=2)
    plt.xlabel('X Position (m)')
    plt.ylabel('Y Position (m)')
    plt.title('Vehicle Trajectory Comparison')
    plt.legend()
    plt.grid(True)
    plt.axis('equal')
    plt.show()

def print_final_states(kin_trajectory, dyn_trajectory):
    """
    Print final states of both models.
    """
    kin_final = kin_trajectory[-1]
    dyn_final = dyn_trajectory[-1]

    print("Final State - Kinematic Model:")
    print(f"  Position: ({kin_final['x']:.2f}, {kin_final['y']:.2f}) m")
    print(f"  Orientation: {kin_final['theta']:.2f} rad")
    print(f"  Velocity: {kin_final['v']:.2f} m/s")
    print(f"  Steering Angle: {kin_final['delta']:.2f} rad")

    print("\nFinal State - Dynamic Model:")
    print(f"  Position: ({dyn_final['x']:.2f}, {dyn_final['y']:.2f}) m")
    print(f"  Orientation: {dyn_final['theta']:.2f} rad")
    print(f"  Velocity: {dyn_final['v']:.2f} m/s (v_x: {dyn_final['v_x']:.2f}, v_y: {dyn_final['v_y']:.2f})")
    print(f"  Yaw Rate: {dyn_final['omega']:.2f} rad/s")
    print(f"  Steering Angle: {dyn_final['delta']:.2f} rad")

if __name__ == "__main__":
    print("Testing Vehicle Dynamics Models...")

    # Run tests
    kin_trajectory = test_kinematic_model()
    dyn_trajectory = test_dynamic_model()

    # Print results
    print_final_states(kin_trajectory, dyn_trajectory)

    # Plot trajectories
    plot_trajectories(kin_trajectory, dyn_trajectory)