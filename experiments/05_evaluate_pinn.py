
import sys
from pathlib import Path

import numpy as np
import torch

# Add the project root to Python's module search path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

# Import our neural network and FDM solver
from src.network import HeatPINN
from src.fdm import solve_heat_fdm


# Set the physical parameter
ALPHA = 0.1

# Load the trained neural network
model = HeatPINN()

# Load the saved model parameters
model_path = project_root / "results" / "pinn_heat_model.pth"
model.load_state_dict(torch.load(model_path, map_location="cpu"))

# Switch the model to evaluation mode
model.eval()

# Solve the heat equation using FDM
x, t, u_fdm, stability = solve_heat_fdm()

# Create a grid of position and time coordinates
X, T = np.meshgrid(x, t)

# Flatten the coordinate grids for neural network input
x_flat = X.reshape(-1, 1)
t_flat = T.reshape(-1, 1)

# Combine coordinates into a two-column input array
inputs = np.hstack((x_flat, t_flat))

# Store predictions in batches to avoid excessive memory usage
predictions = []

with torch.no_grad():

    # Process the coordinates in batches of 8192
    for start in range(0, len(inputs), 8192):

        # Select the current batch
        batch = torch.tensor(
            inputs[start:start + 8192],
            dtype=torch.float32
        )

        # Predict temperatures for this batch
        batch_predictions = model(batch)

        # Store predictions as NumPy arrays
        predictions.append(batch_predictions.numpy())

# Combine all batches and restore the original grid shape
u_pinn = np.concatenate(predictions).reshape(X.shape)

# Calculate the analytical solution
u_exact = (
    np.exp(-ALPHA * np.pi**2 * T)
    * np.sin(np.pi * X)
)


# Define a function to calculate evaluation metrics
def calculate_metrics(predicted, actual):

    # Calculate prediction errors
    error = predicted - actual

    # Calculate mean absolute error
    mae = np.mean(np.abs(error))

    # Calculate root mean squared error
    rmse = np.sqrt(np.mean(error ** 2))

    # Calculate maximum absolute error
    max_error = np.max(np.abs(error))

    # Calculate relative L2 error
    relative_l2 = (
        np.linalg.norm(error) / np.linalg.norm(actual)
    )

    return mae, rmse, max_error, relative_l2


# Evaluate PINN against the analytical solution
pinn_metrics = calculate_metrics(u_pinn, u_exact)

# Evaluate FDM against the analytical solution
fdm_metrics = calculate_metrics(u_fdm, u_exact)


# Display the comparison
print("\nPINN vs FDM: Evaluation Results")
print("--------------------------------")

print("\nMetric                 PINN              FDM")

metric_names = [
    "MAE",
    "RMSE",
    "Maximum Error",
    "Relative L2 Error"
]

# Print each metric for both methods
for name, pinn_value, fdm_value in zip(
    metric_names, pinn_metrics, fdm_metrics
):
    print(
        f"{name:<22} {pinn_value:.8e}    {fdm_value:.8e}"
    )

# Display the final centre temperature comparison
centre_index = len(x) // 2

print("\nFinal centre temperature:")
print("Analytical:", u_exact[-1, centre_index])
print("FDM:", u_fdm[-1, centre_index])
print("PINN:", u_pinn[-1, centre_index])

# Save the predictions and reference solutions
np.savez(
    project_root / "results" / "evaluation_data.npz",
    x=x,
    t=t,
    pinn=u_pinn,
    fdm=u_fdm,
    exact=u_exact
)

print("\nEvaluation data saved successfully!")


# Inspect prediction errors at the four domain corners

print("\nCorner Error Analysis")
print("---------------------")

# Define the four corner coordinates
corners = [
    (0, 0, "Left boundary, initial time"),
    (-1, 0, "Right boundary, initial time"),
    (0, -1, "Left boundary, final time"),
    (-1, -1, "Right boundary, final time")
]

# Display PINN, exact temperature and absolute error
for i, j, description in corners:

    pinn_value = u_pinn[i, j]
    exact_value = u_exact[i, j]
    absolute_error = abs(pinn_value - exact_value)

    print(f"\n{description}")
    print("PINN:", pinn_value)
    print("Exact:", exact_value)
    print("Absolute error:", absolute_error)


# Identify the location of the largest error
absolute_error = np.abs(u_pinn - u_exact)

max_index = np.unravel_index(
    np.argmax(absolute_error),
    absolute_error.shape
)

print("\nLargest error location:")
print("Position:", x[max_index[1]])
print("Time:", t[max_index[0]])
print("Maximum error:", absolute_error[max_index])
