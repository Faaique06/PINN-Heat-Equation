import torch
from pathlib import Path
import sys 

#Locate the project root directory
project_root = Path(__file__).resolve().parent.parent

# Add the project root to Python's module search path
sys.path.insert(0, str(project_root))

# Import the improved network
from src.network import HardConstraintHeatPINN

# Create the hard-constraint PINN
model = HardConstraintHeatPINN()

# Generate sample positions
x = torch.linspace(0, 1, 101).reshape(-1, 1)

# Test the initial condition at t = 0
t_initial = torch.zeros_like(x)

# Combine position and time
initial_inputs = torch.cat((x, t_initial), dim=1)

# Generate predictions
with torch.no_grad():
    initial_predictions = model(initial_inputs)

# Calculate the exact initial temperatures
exact_initial = torch.sin(torch.pi * x)

# Calculate the maximum initial condition error
initial_error = torch.max(
    torch.abs(initial_predictions - exact_initial)
)

# Generate sample times for boundary testing
t = torch.linspace(0, 1, 101).reshape(-1, 1)

# Create left and right boundary inputs
left_inputs = torch.cat((torch.zeros_like(t), t), dim=1)
right_inputs = torch.cat((torch.ones_like(t), t), dim=1)

# Predict boundary temperatures
with torch.no_grad():
    left_predictions = model(left_inputs)
    right_predictions = model(right_inputs)

# Display the maximum errors
print("Hard Constraint Verification")
print("----------------------------")
print("Initial condition error:", initial_error.item())
print("Left boundary maximum:", torch.max(torch.abs(left_predictions)).item())
print("Right boundary maximum:", torch.max(torch.abs(right_predictions)).item())
