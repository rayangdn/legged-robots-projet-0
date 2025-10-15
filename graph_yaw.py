import matplotlib.pyplot as plt
import numpy as np
Fy = np.array([50, 60 , 70, 80, 90, 100, 110, 120, 130, 140])
yaw_x = np.array([90.13, 109.36,  127.93, 144.19, 157.80, 174.21, 189.4, 196.01 , 197.04, 195.92])

Fz = np.array([100, 110, 120, 130, 140, 150, 160])

yaw_z = np.array([90.13, 97.06, 104.59,  112.24, 120.11, 126.71, 132.78])


yaw_0 = np.array([ 1, 1.5, 2, 2.5, 3, 3.5])

f0 = np.array([74.39, 87.70, 90.13, 86.24, 79.76, 72.05])
yaw_1 = np.array([0.6,  0.7, 0.8,0.9, 1, 1.1, 1.2])
f1 = np.array([93.55, 93.81,92.62, 91.36, 90.13, 89.30, 88.74])

# Create 2x2 subplot grid
fig, axes = plt.subplots(2, 2, figsize=(12, 9))

# --- Top-left: Jump Height ---
axes[0, 0].plot(Fy,yaw_x, 'o-b', linewidth=2)
axes[0, 0].set_title("yaw vs Fy")
axes[0, 0].set_xlabel("Fy (N)")
axes[0, 0].set_ylabel("yaw (°)")

# --- Top-right: yaw ---
axes[0, 1].plot(Fz, yaw_z, 'o-g', linewidth=2)
axes[0, 1].set_title("yaw vs Fz")
axes[0, 1].set_xlabel("Fz (N)")
axes[0, 1].set_ylabel("yaw (°)")


# --- Bottom-left: f0 ---
axes[1, 0].plot(yaw_0, f0, 'o-r', linewidth=2)
axes[1, 0].set_title("yaw vs f0")
axes[1, 0].set_xlabel("f0 (Hz)")
axes[1, 0].set_ylabel("yaw (°)")

# --- Bottom-right: f1 ---
axes[1, 1].plot(yaw_1, f1, 'o-m', linewidth=2)
axes[1, 1].set_title("yaw vs f1")
axes[1, 1].set_xlabel("f1 (Hz)")
axes[1, 1].set_ylabel("yaw (°)")


# Beautify layout
for ax in axes.flat:
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
