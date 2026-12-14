
import sys
from pathlib import Path

import numpy as np
import torch
import csv

# Add the project root to Python's module search path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

# Import both neural network architectures and the FDM solver
from src.network import HeatPINN, HardConstraintHeatPINN
from src.fdm import solve_heat_fdm


# Load the original evaluation grid and reference solution
data = np.load(project_root / "results" / "evaluation_data.npz")

x = data["x"]
t = data["t"]
u_exact = data["exact"]
u_fdm = data["fdm"]

# Create the improved hard-constraint model
hard_model = HardConstraintHeatPINN()

# Load its trained parameters
hard_model.load_state_dict(
    torch.load(
        project_root / "results" / "pinn_hard_model.pth",
        map_location="cpu"
    )
)

# Switch to evaluation mode
hard_model.eval()

# Create position-time coordinate grids
X, T = np.meshgrid(x, t)

# Flatten the coordinates for neural network input
inputs = np.column_stack((X.ravel(), T.ravel()))

# Store hard-constraint predictions
predictions = []

# Disable gradient tracking during evaluation
with torch.no_grad():

    # Process predictions in manageable batches
    for start in range(0, len(inputs), 8192):

        # Convert the current batch to a PyTorch tensor
        batch = torch.tensor(
            inputs[start:start + 8192],
            dtype=torch.float32
        )

        # Predict temperatures
        output = hard_model(batch)

        # Store predictions as NumPy arrays
        predictions.append(output.numpy())

# Restore the original temperature grid shape
u_hard = np.concatenate(predictions).reshape(X.shape)


# Calculate evaluation metrics
def calculate_metrics(predicted, actual):

    # Calculate prediction errors
    error = predicted - actual

    # Calculate MAE
    mae = np.mean(np.abs(error))

    # Calculate RMSE
    rmse = np.sqrt(np.mean(error ** 2))

    # Calculate maximum absolute error
    max_error = np.max(np.abs(error))

    # Calculate relative L2 error
    relative_l2 = (
        np.linalg.norm(error) / np.linalg.norm(actual)
    )

    return mae, rmse, max_error, relative_l2


# Load original PINN predictions from saved evaluation data
u_original = data["pinn"]

# Calculate metrics for all three methods
original_metrics = calculate_metrics(u_original, u_exact)
hard_metrics = calculate_metrics(u_hard, u_exact)
fdm_metrics = calculate_metrics(u_fdm, u_exact)

# Display the comparison
print("\nThree-Method Comparison")
print("-----------------------------------------------")
print(f"{'Metric':<20} {'Original PINN':>14} {'Hard PINN':>14} {'FDM':>14}")

# Pair metric names with their calculated values
metric_names = ["MAE", "RMSE", "Maximum Error", "Relative L2"]

for i, name in enumerate(metric_names):

    # Display each method's metric
    print(
        f"{name:<20} "
        f"{original_metrics[i]:>14.7e} "
        f"{hard_metrics[i]:>14.7e} "
        f"{fdm_metrics[i]:>14.7e}"
    )


# Find the largest error location for the hard PINN
hard_error = np.abs(u_hard - u_exact)

max_index = np.unravel_index(
    np.argmax(hard_error),
    hard_error.shape
)

print("\nHard PINN maximum error location:")
print("Position:", x[max_index[1]])
print("Time:", t[max_index[0]])
print("Maximum error:", hard_error[max_index])


# Check the final centre temperature
centre_index = len(x) // 2

print("\nFinal centre temperature:")
print("Analytical:", u_exact[-1, centre_index])
print("Original PINN:", u_original[-1, centre_index])
print("Hard PINN:", u_hard[-1, centre_index])
print("FDM:", u_fdm[-1, centre_index])


# Save the improved evaluation results separately
np.savez(
    project_root / "results" / "hard_evaluation_data.npz",
    x=x,
    t=t,
    hard_pinn=u_hard,
    exact=u_exact
)

# Save comparison metrics to CSV
with open(
    project_root / "results" / "model_comparison.csv",
    "w",
    newline=""
) as file:

    # Create a CSV writer
    writer = csv.writer(file)

    # Write column headings
    writer.writerow(["Metric", "Original_PINN", "Hard_PINN", "FDM"])

    # Write the comparison values
    for i, name in enumerate(metric_names):
        writer.writerow([
            name,
            original_metrics[i],
            hard_metrics[i],
            fdm_metrics[i]
        ])

print("\nComparison results saved successfully!")
