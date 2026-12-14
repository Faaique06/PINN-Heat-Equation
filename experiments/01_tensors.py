import torch

# Create three spatial coordinates
x = torch.tensor([[0.1], [0.3], [0.5]])

# Create three corresponding time values
t = torch.tensor([[0.0], [0.2], [0.4]])

# Combine position and time into a single input matrix
X = torch.cat((x, t), dim=1)

# Display all tensors
print("Spatial coordinates:\n", x)
print("\nTime coordinates:\n", t)
print("\nCombined input:\n", X)

# Inspect tensor dimensions
print("\nInput shape:", X.shape)
print("Number of dimensions:", X.ndim)

# Perform a simple tensor operation
print("\nX multiplied by 2:\n", X * 2)