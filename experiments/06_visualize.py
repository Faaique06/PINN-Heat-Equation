
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Locate the project root
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

# Load the saved evaluation results
data = np.load(project_root / "results" / "evaluation_data.npz")

# Extract coordinates and temperature distributions
x = data["x"]
t = data["t"]
u_pinn = data["pinn"]
u_fdm = data["fdm"]
u_exact = data["exact"]

# Load the recorded training losses
history = pd.read_csv(
    project_root / "results" / "training_history.csv"
)

# Create the visualization output directory
visual_dir = project_root / "visualizations"
visual_dir.mkdir(exist_ok=True)


# ------------------------------------------------
# Plot 1: Training loss curves
# ------------------------------------------------

plt.figure(figsize=(9, 5))

# Plot all three individual losses and total loss
plt.plot(history["epoch"], history["physics_loss"], label="Physics")
plt.plot(history["epoch"], history["initial_loss"], label="Initial")
plt.plot(history["epoch"], history["boundary_loss"], label="Boundary")
plt.plot(history["epoch"], history["total_loss"], label="Total")

# Use a logarithmic scale to show decreasing losses clearly
plt.yscale("log")

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("PINN Training Loss")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig(visual_dir / "training_loss.png", dpi=300)
plt.close()


# ------------------------------------------------
# Plot 2: Analytical temperature distribution
# ------------------------------------------------

plt.figure(figsize=(9, 5))

plt.contourf(x, t, u_exact, levels=50, cmap="inferno")
plt.colorbar(label="Temperature")

plt.xlabel("Position (x)")
plt.ylabel("Time (t)")
plt.title("Analytical Heat Equation Solution")

plt.tight_layout()
plt.savefig(visual_dir / "analytical_solution.png", dpi=300)
plt.close()


# ------------------------------------------------
# Plot 3: PINN temperature distribution
# ------------------------------------------------

plt.figure(figsize=(9, 5))

plt.contourf(x, t, u_pinn, levels=50, cmap="inferno")
plt.colorbar(label="Temperature")

plt.xlabel("Position (x)")
plt.ylabel("Time (t)")
plt.title("PINN Predicted Temperature")

plt.tight_layout()
plt.savefig(visual_dir / "pinn_solution.png", dpi=300)
plt.close()


# ------------------------------------------------
# Plot 4: PINN absolute error
# ------------------------------------------------

pinn_error = np.abs(u_pinn - u_exact)

plt.figure(figsize=(9, 5))

plt.contourf(x, t, pinn_error, levels=50, cmap="magma")
plt.colorbar(label="Absolute Error")

plt.xlabel("Position (x)")
plt.ylabel("Time (t)")
plt.title("PINN Absolute Error")

plt.tight_layout()
plt.savefig(visual_dir / "pinn_error.png", dpi=300)
plt.close()


# ------------------------------------------------
# Plot 5: FDM absolute error
# ------------------------------------------------

fdm_error = np.abs(u_fdm - u_exact)

plt.figure(figsize=(9, 5))

plt.contourf(x, t, fdm_error, levels=50, cmap="magma")
plt.colorbar(label="Absolute Error")

plt.xlabel("Position (x)")
plt.ylabel("Time (t)")
plt.title("FDM Absolute Error")

plt.tight_layout()
plt.savefig(visual_dir / "fdm_error.png", dpi=300)
plt.close()


# ------------------------------------------------
# Plot 6: Temperature profiles at selected times
# ------------------------------------------------

plt.figure(figsize=(9, 5))

# Select representative time indices
time_indices = [0, 625, 1250, 1875, 2500]

for index in time_indices:

    # Plot the analytical temperature profile
    plt.plot(
        x,
        u_exact[index],
        label=f"Exact, t={t[index]:.2f}"
    )

    # Plot the PINN prediction using dashed lines
    plt.plot(
        x,
        u_pinn[index],
        linestyle="--",
        alpha=0.7
    )

plt.xlabel("Position (x)")
plt.ylabel("Temperature")
plt.title("Analytical and PINN Temperature Profiles")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig(visual_dir / "temperature_profiles.png", dpi=300)
plt.close()


# Display completion information
print("All visualizations generated successfully!")

# List the generated image files
for file in visual_dir.glob("*.png"):
    print(file.name)
