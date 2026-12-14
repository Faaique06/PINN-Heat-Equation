
import torch
import time
from pathlib import Path

# Import the improved architecture and existing loss functions
from src.network import HardConstraintHeatPINN
from src.pinn import calculate_physics_residual

# Set a reproducible random seed
torch.manual_seed(42)

# Define physical and training parameters
ALPHA = 0.1
N_PHYSICS = 500
EPOCHS = 3000
LEARNING_RATE = 0.001

# Create the hard-constraint model
model = HardConstraintHeatPINN()

# Create the Adam optimizer
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

# Store training losses
loss_history = []

# Start measuring training time
start_time = time.time()

# Begin training
for epoch in range(EPOCHS):

    # Generate random interior coordinates
    x_physics = torch.rand(
        N_PHYSICS, 1, requires_grad=True
    )
    t_physics = torch.rand(
        N_PHYSICS, 1, requires_grad=True
    )

    # Calculate the physics residual
    residual = calculate_physics_residual(
        model, x_physics, t_physics, ALPHA
    )

    # Calculate mean squared physics loss
    physics_loss = torch.mean(residual ** 2)

    # Clear previous gradients
    optimizer.zero_grad()

    # Backpropagate the physics loss
    physics_loss.backward()

    # Update network parameters
    optimizer.step()

    # Record the loss every 100 epochs
    if (epoch + 1) % 100 == 0:
        loss_history.append(
            [epoch + 1, physics_loss.item()]
        )

    # Display progress every 500 epochs
    if (epoch + 1) % 500 == 0:
        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Physics Loss: {physics_loss.item():.8f}"
        )

# Calculate training duration
training_time = time.time() - start_time

# Locate the results directory
project_root = Path(__file__).resolve().parent.parent
results_dir = project_root / "results"
results_dir.mkdir(exist_ok=True)

# Save the improved model separately
model_path = results_dir / "pinn_hard_model.pth"
torch.save(model.state_dict(), model_path)

# Save training history
import csv

history_path = results_dir / "hard_training_history.csv"

with open(history_path, "w", newline="") as file:

    # Create a CSV writer
    writer = csv.writer(file)

    # Write column headings
    writer.writerow(["epoch", "physics_loss"])

    # Write recorded training losses
    writer.writerows(loss_history)

# Display final results
print("\nHard-constraint training completed!")
print("Training time:", round(training_time, 2), "seconds")
print("Final physics loss:", physics_loss.item())
print("Model saved to:", model_path)
