
import torch
import torch.nn as nn

# Import the neural network class
from src.network import HeatPINN


# Calculate the residual of the 1D heat equation
def calculate_physics_residual(model, x, t, alpha=0.1):

    # Combine position and time into a two-column input
    inputs = torch.cat((x, t), dim=1)

    # Predict temperature using the neural network
    u = model(inputs)

    # Calculate first derivatives with respect to x and t
    derivatives = torch.autograd.grad(
        u,
        inputs,
        grad_outputs=torch.ones_like(u),
        create_graph=True
    )[0]

    # Extract spatial and temporal derivatives
    u_x = derivatives[:, 0:1]
    u_t = derivatives[:, 1:2]

    # Calculate the second spatial derivative
    u_xx = torch.autograd.grad(
        u_x,
        inputs,
        grad_outputs=torch.ones_like(u_x),
        create_graph=True
    )[0][:, 0:1]

    # Calculate the heat equation residual
    physics_residual = u_t - alpha * u_xx

    return physics_residual


# Calculate the initial condition loss
def calculate_initial_loss(model, x):

    # Create a column of zero time values
    t = torch.zeros_like(x)

    # Combine position and time into network inputs
    inputs = torch.cat((x, t), dim=1)

    # Predict the initial temperature
    predicted = model(inputs)

    # Calculate the exact initial temperature
    actual = torch.sin(torch.pi * x)

    # Calculate mean squared error
    loss = torch.mean((predicted - actual) ** 2)

    return loss


# Calculate the boundary condition loss
def calculate_boundary_loss(model, t):

    # Create coordinates for the left boundary (x = 0)
    x_left = torch.zeros_like(t)

    # Create coordinates for the right boundary (x = 1)
    x_right = torch.ones_like(t)

    # Combine boundary positions with their time values
    left_inputs = torch.cat((x_left, t), dim=1)
    right_inputs = torch.cat((x_right, t), dim=1)

    # Predict temperatures at both boundaries
    u_left = model(left_inputs)
    u_right = model(right_inputs)

    # Calculate the mean squared boundary error
    loss = torch.mean(u_left ** 2) + torch.mean(u_right ** 2)

    return loss



# Run the test only when pinn.py is executed directly
if __name__ == "__main__":

    # Create the neural network
    model = HeatPINN()

    # Generate random coordinates for physics training
    x_physics = torch.rand(100, 1, requires_grad=True)
    t_physics = torch.rand(100, 1, requires_grad=True)

    # Generate random positions for initial conditions
    x_initial = torch.rand(100, 1)

    # Generate random times for boundary conditions
    t_boundary = torch.rand(100, 1)

    # Calculate physics loss
    residual = calculate_physics_residual(
        model, x_physics, t_physics
    )
    physics_loss = torch.mean(residual ** 2)

    # Calculate initial condition loss
    initial_loss = calculate_initial_loss(
        model, x_initial
    )

    # Calculate boundary condition loss
    boundary_loss = calculate_boundary_loss(
        model, t_boundary
    )

    # Combine all three losses
    total_loss = physics_loss + initial_loss + boundary_loss

    # Display the losses
    print("Physics loss:", physics_loss.item())
    print("Initial condition loss:", initial_loss.item())
    print("Boundary condition loss:", boundary_loss.item())
    print("Total loss:", total_loss.item())