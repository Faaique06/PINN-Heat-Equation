
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# 1. LOAD EVALUATION DATA

# Locate the project root directory.
project_root = Path(__file__).resolve().parent.parent

# Load the original PINN and FDM evaluation results.
original_data = np.load(
    project_root / "results" / "evaluation_data.npz"
)

# Load the hard-constraint PINN evaluation results.
hard_data = np.load(
    project_root / "results" / "hard_evaluation_data.npz"
)

# Extract the spatial and temporal coordinates.
x = original_data["x"]
t = original_data["t"]

# Extract temperature predictions from all methods.
u_exact = original_data["exact"]
u_fdm = original_data["fdm"]
u_original = original_data["pinn"]
u_hard = hard_data["hard_pinn"]

# 2. CALCULATE ABSOLUTE ERRORS

# Calculate the absolute difference between each prediction
# and the analytical solution.
error_original = np.abs(u_original - u_exact)
error_hard = np.abs(u_hard - u_exact)
error_fdm = np.abs(u_fdm - u_exact)

# 3. CREATE OUTPUT DIRECTORY

# Create the visualization directory if it does not exist.
visual_dir = project_root / "visualizations"
visual_dir.mkdir(parents=True, exist_ok=True)

# Use consistent font and plotting defaults.
plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "figure.titlesize": 15
})

# PLOT 1: FINAL TEMPERATURE PROFILE COMPARISON

fig, ax = plt.subplots(figsize=(10, 6))

# Plot the analytical solution.
ax.plot(
    x, u_exact[-1],
    label="Analytical",
    linewidth=2.5
)

# Plot the FDM prediction.
ax.plot(
    x, u_fdm[-1],
    linestyle="--",
    label="FDM",
    linewidth=1.8
)

# Plot the original soft-constraint PINN prediction.
ax.plot(
    x, u_original[-1],
    linestyle=":",
    label="Original PINN",
    linewidth=2
)

# Plot the hard-constraint PINN prediction.
ax.plot(
    x, u_hard[-1],
    linestyle="-.",
    label="Hard PINN",
    linewidth=1.8
)

# Add labels, title, legend and grid.
ax.set_xlabel("Position (x)")
ax.set_ylabel("Temperature")
ax.set_title("Final Temperature Profile Comparison")
ax.legend()
ax.grid(True, alpha=0.3)

# Adjust spacing and save the figure.
fig.tight_layout()
fig.savefig(
    visual_dir / "final_temperature_comparison.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close(fig)

# PLOT 2: THREE-METHOD ABSOLUTE ERROR COMPARISON

# Create three side-by-side plots.
fig, axes = plt.subplots(
    1, 3,
    figsize=(17, 5.5),
    constrained_layout=True
)

# Store error arrays and their titles.
error_data = [
    (error_original, "Original PINN Error"),
    (error_hard, "Hard PINN Error"),
    (error_fdm, "FDM Error")
]

# Plot each method with its own independent colour scale.
for ax, (error, title) in zip(axes, error_data):

    # Create a filled contour plot.
    contour = ax.contourf(
        x,
        t,
        error,
        levels=50,
        cmap="magma"
    )

    # Add an individual colour bar for this method.
    fig.colorbar(
        contour,
        ax=ax,
        label="Absolute Error"
    )

    # Add title and axis labels.
    ax.set_title(title)
    ax.set_xlabel("Position (x)")
    ax.set_ylabel("Time (t)")

# Add an overall figure title.
fig.suptitle("Absolute Error Comparison")

# Save the figure without overlapping colour bars.
fig.savefig(
    visual_dir / "three_method_error_comparison.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close(fig)

# PLOT 3: TEMPERATURE EVOLUTION AT THE ROD CENTRE

# Find the spatial index closest to the centre of the rod.
centre_index = len(x) // 2

fig, ax = plt.subplots(figsize=(10, 6))

# Plot centre temperature predicted by each method.
ax.plot(
    t,
    u_exact[:, centre_index],
    label="Analytical",
    linewidth=2.5
)

ax.plot(
    t,
    u_fdm[:, centre_index],
    linestyle="--",
    label="FDM",
    linewidth=1.8
)

ax.plot(
    t,
    u_original[:, centre_index],
    linestyle=":",
    label="Original PINN",
    linewidth=2
)

ax.plot(
    t,
    u_hard[:, centre_index],
    linestyle="-.",
    label="Hard PINN",
    linewidth=1.8
)

# Add labels and formatting.
ax.set_xlabel("Time (t)")
ax.set_ylabel("Centre Temperature")
ax.set_title("Temperature Evolution at Rod Centre")
ax.legend()
ax.grid(True, alpha=0.3)

# Save the figure.
fig.tight_layout()
fig.savefig(
    visual_dir / "centre_temperature_comparison.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close(fig)

# PLOT 4: ANALYTICAL VS PINN TEMPERATURE PROFILES

# Select five representative time points.
selected_times = [0.00, 0.25, 0.50, 0.75, 1.00]

fig, ax = plt.subplots(figsize=(11, 7))

# Plot analytical and original PINN profiles at each time.
for time_value in selected_times:

    # Find the closest available time index.
    time_index = np.argmin(np.abs(t - time_value))

    # Plot the analytical temperature profile.
    ax.plot(
        x,
        u_exact[time_index, :],
        linestyle="-",
        linewidth=2,
        label=f"Analytical, t={time_value:.2f}"
    )

    # Plot the corresponding PINN temperature profile.
    ax.plot(
        x,
        u_original[time_index, :],
        linestyle="--",
        linewidth=1.5,
        label=f"PINN, t={time_value:.2f}"
    )

# Add labels and formatting.
ax.set_xlabel("Position (x)")
ax.set_ylabel("Temperature")
ax.set_title("Analytical and PINN Temperature Profiles")

# Use two legend columns to keep the legend compact.
ax.legend(fontsize=8, ncol=2)
ax.grid(True, alpha=0.3)

# Save the figure.
fig.tight_layout()
fig.savefig(
    visual_dir / "temperature_profiles.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close(fig)

# 5. COMPLETION MESSAGE

print("\nFinal comparison visualizations generated successfully!")

# Display the names of all saved visualization files.
print("\nSaved visualization files:")

for file in sorted(visual_dir.glob("*.png")):
    print(f" - {file.name}")
