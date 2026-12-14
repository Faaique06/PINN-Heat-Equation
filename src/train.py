
import torch
import csv
import time
from pathlib import Path

# Import our neural network and PINN loss functions
from src.network import HeatPINN
from src.pinn import (
    calculate_physics_residual,
    calculate_initial_loss,
    calculate_boundary_loss
)


# Set a random seed so experiments can be reproduced
torch.manual_seed(42)

# Define the physical parameter
ALPHA = 0.1

# Define the training configuration
N_PHYSICS = 500
N_INITIAL = 200
N_BOUNDARY = 200
EPOCHS = 3000
LEARNING_RATE = 0.001


# Create the neural network
model = HeatPINN()

# Create the Adam optimizer
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

# Store training losses for later analysis
loss_history = []

# Start measuring training time
start_time = time.time()


# Begin the training loop
for epoch in range(EPOCHS):

    # Generate random coordinates for physics training
    x_physics = torch.rand(N_PHYSICS, 1, requires_grad=True)
    t_physics = torch.rand(N_PHYSICS, 1, requires_grad=True)

    # Generate random positions for the initial condition
    x_initial = torch.rand(N_INITIAL, 1)

    # Generate random times for the boundary conditions
    t_boundary = torch.rand(N_BOUNDARY, 1)

    # Calculate the physics loss
    residual = calculate_physics_residual(
        model,
        x_physics,
        t_physics,
        ALPHA
    )
    physics_loss = torch.mean(residual ** 2)

    # Calculate the initial condition loss
    initial_loss = calculate_initial_loss(
        model,
        x_initial
    )

    # Calculate the boundary condition loss
    boundary_loss = calculate_boundary_loss(
        model,
        t_boundary
    )

    # Combine all three loss components
    total_loss = physics_loss + initial_loss + boundary_loss

    # Clear gradients from the previous iteration
    optimizer.zero_grad()

    # Calculate gradients using backpropagation
    total_loss.backward()

    # Update the neural network parameters
    optimizer.step()

    # Save loss values periodically
    if (epoch + 1) % 100 == 0:
        loss_history.append([
            epoch + 1,
            physics_loss.item(),
            initial_loss.item(),
            boundary_loss.item(),
            total_loss.item()
        ])

    # Display progress every 500 iterations
    if (epoch + 1) % 500 == 0:
        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Total Loss: {total_loss.item():.6f} | "
            f"Physics: {physics_loss.item():.6f} | "
            f"Initial: {initial_loss.item():.6f} | "
            f"Boundary: {boundary_loss.item():.6f}"
        )


# Calculate total training time
training_time = time.time() - start_time

# Find the project root directory
project_root = Path(__file__).resolve().parent.parent

# Create the results directory if it doesn't exist
results_dir = project_root / "results"
results_dir.mkdir(exist_ok=True)

# Save the trained neural network parameters
model_path = results_dir / "pinn_heat_model.pth"
torch.save(model.state_dict(), model_path)

# Save the training history as a CSV file
history_path = results_dir / "training_history.csv"

with open(history_path, "w", newline="") as file:

    # Create a CSV writer
    writer = csv.writer(file)

    # Write the column headings
    writer.writerow([
        "epoch",
        "physics_loss",
        "initial_loss",
        "boundary_loss",
        "total_loss"
    ])

    # Write the recorded loss values
    writer.writerows(loss_history)


# Display the final training information
print("\nTraining completed!")
print("Training time:", round(training_time, 2), "seconds")
print("Final total loss:", total_loss.item())
print("Model saved to:", model_path)
print("Training history saved to:", history_path)
