import numpy as np

class VehicleDynamics:
    """
    Vehicle dynamics class implementing both kinematic and dynamic bicycle models.
    """

    def __init__(self, x=0.0, y=0.0, theta=0.0, v=0.0, delta=0.0,
                 L=2.5, L_f=1.25, L_r=1.25, m=1500.0, I_z=3000.0,
                 C_f=15000.0, C_r=15000.0, mu=0.8):
        """
        Initialize vehicle state and parameters.

        Parameters:
        - x, y: position (m)
        - theta: yaw angle (rad)
        - v: longitudinal velocity (m/s)
        - delta: steering angle (rad)
        - L: wheelbase (m)
        - L_f, L_r: distances from CG to front/rear axles (m)
        - m: mass (kg)
        - I_z: yaw inertia (kg*m^2)
        - C_f, C_r: front/rear cornering stiffness (N/rad)
        - mu: friction coefficient
        """
        # State variables
        self.x = x
        self.y = y
        self.theta = theta
        self.v = v  # For kinematic model
        self.delta = delta

        # Additional states for dynamic model
        self.v_x = v  # longitudinal velocity
        self.v_y = 0.0  # lateral velocity
        self.omega = 0.0  # yaw rate

        # Parameters
        self.L = L
        self.L_f = L_f
        self.L_r = L_r
        self.m = m
        self.I_z = I_z
        self.C_f = C_f
        self.C_r = C_r
        self.mu = mu

    def kinematic_update(self, dt, accel, delta_rate):
        """
        Update vehicle state using kinematic bicycle model.

        Parameters:
        - dt: time step (s)
        - accel: longitudinal acceleration (m/s^2)
        - delta_rate: steering angle rate (rad/s)
        """
        # Update velocity
        self.v += accel * dt

        # Update steering angle
        self.delta += delta_rate * dt

        # Kinematic model equations
        theta_dot = self.v / self.L * np.tan(self.delta)
        x_dot = self.v * np.cos(self.theta)
        y_dot = self.v * np.sin(self.theta)

        # Update position and orientation
        self.theta += theta_dot * dt
        self.x += x_dot * dt
        self.y += y_dot * dt

    def dynamic_update(self, dt, F_x, delta_rate):
        """
        Update vehicle state using dynamic bicycle model.

        Parameters:
        - dt: time step (s)
        - F_x: longitudinal force (N)
        - delta_rate: steering angle rate (rad/s)
        """
        # Update steering angle
        self.delta += delta_rate * dt

        # Slip angles
        if abs(self.v_x) > 1e-6:
            alpha_f = self.delta - np.arctan2(self.v_y + self.L_f * self.omega, self.v_x)
            alpha_r = -np.arctan2(self.v_y - self.L_r * self.omega, self.v_x)
        else:
            alpha_f = 0.0
            alpha_r = 0.0

        # Lateral forces (simplified linear tire model)
        F_yf = -self.C_f * alpha_f
        F_yr = -self.C_r * alpha_r

        # Limit forces by friction
        F_yf_max = self.mu * self.m * 9.81 * self.L_f / (self.L_f + self.L_r)
        F_yr_max = self.mu * self.m * 9.81 * self.L_r / (self.L_f + self.L_r)
        F_yf = np.clip(F_yf, -F_yf_max, F_yf_max)
        F_yr = np.clip(F_yr, -F_yr_max, F_yr_max)

        # Dynamic equations
        v_x_dot = (1/self.m) * (F_x - F_yf * np.sin(self.delta)) + self.v_y * self.omega
        v_y_dot = (1/self.m) * (F_yf * np.cos(self.delta) + F_yr) - self.v_x * self.omega
        omega_dot = (1/self.I_z) * (self.L_f * F_yf * np.cos(self.delta) - self.L_r * F_yr)

        # Update velocities
        self.v_x += v_x_dot * dt
        self.v_y += v_y_dot * dt
        self.omega += omega_dot * dt

        # Update position and orientation
        x_dot = self.v_x * np.cos(self.theta) - self.v_y * np.sin(self.theta)
        y_dot = self.v_x * np.sin(self.theta) + self.v_y * np.cos(self.theta)
        theta_dot = self.omega

        self.x += x_dot * dt
        self.y += y_dot * dt
        self.theta += theta_dot * dt

        # Update longitudinal velocity for kinematic compatibility
        self.v = np.sqrt(self.v_x**2 + self.v_y**2)

    def get_state(self):
        """
        Get current vehicle state.

        Returns:
        - dict: state variables
        """
        return {
            'x': self.x,
            'y': self.y,
            'theta': self.theta,
            'v': self.v,
            'delta': self.delta,
            'v_x': self.v_x,
            'v_y': self.v_y,
            'omega': self.omega
        }
