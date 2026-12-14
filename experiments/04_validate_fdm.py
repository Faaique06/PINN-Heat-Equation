
import numpy as np

import sys
from pathlib import Path

# Add the project root directory to Python's module search path
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

# Import the FDM solver
from src.fdm import solve_heat_fdm


# Solve the heat equation numerically
x, t, u_fdm, r = solve_heat_fdm()

# Create a grid of spatial and temporal coordinates
X, T = np.meshgrid(x, t)

# Calculate the exact analytical solution at every grid point
u_exact = (
    np.exp(-0.1 * np.pi**2 * T)
    * np.sin(np.pi * X)
)

# Calculate the difference between numerical and exact solutions
error = u_fdm - u_exact

# Calculate evaluation metrics over the complete temperature field
mae = np.mean(np.abs(error))
rmse = np.sqrt(np.mean(error**2))
max_error = np.max(np.abs(error))

# Calculate relative L2 error
relative_l2 = (
    np.linalg.norm(error) / np.linalg.norm(u_exact)
)

# Display the results
print("FDM Validation Results")
print("----------------------")
print("MAE:", mae)
print("RMSE:", rmse)
print("Maximum absolute error:", max_error)
print("Relative L2 error:", relative_l2)

# Compare the final centre temperature
print("\nFinal centre temperature:")
print("FDM:", u_fdm[-1, len(x) // 2])
print("Exact:", u_exact[-1, len(x) // 2])
