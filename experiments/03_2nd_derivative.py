
import torch

# Create x and enable gradient tracking
x = torch.tensor(2.0, requires_grad=True)

# Define the function y = x^3
y = x ** 3

# Calculate the first derivative while retaining its computation graph
first_derivative = torch.autograd.grad(
    y, x, create_graph=True
)[0]

# Calculate the second derivative
second_derivative = torch.autograd.grad(
    first_derivative, x
)[0]

# Display both derivatives
print("First derivative:", first_derivative.item())
print("Second derivative:", second_derivative.item())
