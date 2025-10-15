import matplotlib.pyplot as plt
import numpy as np

# Example data
Fx = np.array([40, 50, 60 , 70, 80, 90, 100, 110, 120])
forward_distance_x = np.array([3.5, 4.6,  5.6, 6.35, 7.3, 8.35, 9.36, 9.83 , 10.63])
Fz = np.array([80, 90, 100, 110, 120, 130])

forward_distance_z = np.array([2.95, 3.66,  4.6, 5.67, 7.6, 6.3])

forward_distance_zy = np.array([1.7, 0,  0.34, 0.11, 7.3, 8.35])


forward_distance_0 = np.array([ 1, 1.5, 2, 2.5, 3, 3.5])

f0 = np.array([3.76,4.66, 4.6, 4.19, 3.7, 2.72])
forward_distance_1 = np.array([ 0.8,0.9, 1, 1.1, 1.2, 1.3])
f1 = np.array([3.17, 4.01, 4.66, 5.27, 5.76, 6.6])

# Create 2x2 subplot grid
fig, axes = plt.subplots(2, 2, figsize=(12, 9))

# --- Top-left: Jump Height ---
axes[0, 0].plot(Fx,forward_distance_x, 'o-b', linewidth=2)
axes[0, 0].set_title("Forward Distance vs Fx")
axes[0, 0].set_xlabel("Fx (N)")
axes[0, 0].set_ylabel("Forward Distance (m)")

# --- Top-right: Forward Distance ---
axes[0, 1].plot(Fz, forward_distance_z, 'o-g', linewidth=2)
axes[0, 1].set_title("Forward Distance vs Fz")
axes[0, 1].set_xlabel("Fz (N)")
axes[0, 1].set_ylabel("Forward Distance (m)")


# --- Bottom-left: f0 ---
axes[1, 0].plot(forward_distance_0, f0, 'o-r', linewidth=2)
axes[1, 0].set_title("Forward Distance vs f0")
axes[1, 0].set_xlabel("f0 (Hz)")
axes[1, 0].set_ylabel("Forward Distance (m)")

# --- Bottom-right: f1 ---
axes[1, 1].plot(forward_distance_1, f1, 'o-m', linewidth=2)
axes[1, 1].set_title("Forward Distance vs f1")
axes[1, 1].set_xlabel("f1 (Hz)")
axes[1, 1].set_ylabel("Forward Distance (m)")


# Beautify layout
for ax in axes.flat:
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
