import torch

# Create a variable and enable gradient tracking
x = torch.tensor(3.0, requires_grad=True)

# Define a mathematical function
y = x ** 2

# Ask PyTorch to calculate dy/dx
y.backward()

# Display the original value, function output, and derivative
print("x:", x.item())
print("y:", y.item())
print("dy/dx:", x.grad.item())