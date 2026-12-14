import math

# Define two input values: spatial position and time
x = 0.5
t = 0.2

# Initialize weights and bias
w1 = 0.8
w2 = 0.4
b = 0.1

# Calculate the weighted sum of inputs
z = w1 * x + w2 * t + b

# Apply the nonlinear Tanh activation function
output = math.tanh(z)

# Display the results
print("Weighted sum:", z)
print("Neuron output:", output)