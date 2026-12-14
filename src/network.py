
import torch
import torch.nn as nn


# Original PINN architecture with two inputs and one output
class HeatPINN(nn.Module):

    def __init__(self):
        super().__init__()

        # First hidden layer
        self.layer1 = nn.Linear(2, 32)

        # Second hidden layer
        self.layer2 = nn.Linear(32, 32)

        # Output layer
        self.output_layer = nn.Linear(32, 1)

        # Smooth activation function
        self.activation = nn.Tanh()

    def forward(self, inputs):

        # Pass inputs through the hidden layers
        x = self.activation(self.layer1(inputs))
        x = self.activation(self.layer2(x))

        # Predict temperature
        return self.output_layer(x)


# Improved PINN with exact initial and boundary conditions
class HardConstraintHeatPINN(nn.Module):

    def __init__(self):
        super().__init__()

        # Reuse the original neural network
        self.network = HeatPINN()

    def forward(self, inputs):

        # Extract position and time
        x = inputs[:, 0:1]
        t = inputs[:, 1:2]

        # Calculate unconstrained neural network output
        raw_output = self.network(inputs)

        # Exact initial temperature profile
        initial_temperature = torch.sin(torch.pi * x)

        # Correction term that vanishes at t=0 and both boundaries
        correction = t * x * (1.0 - x) * raw_output

        # Return temperature satisfying all three constraints
        return initial_temperature + correction


# Test the original network when this file is executed directly
if __name__ == "__main__":

    # Create the original model
    model = HeatPINN()

    # Create sample coordinates
    inputs = torch.tensor([
        [0.1, 0.0],
        [0.5, 0.2],
        [0.9, 0.4]
    ], dtype=torch.float32)

    # Generate predictions
    predictions = model(inputs)

    # Display predictions and parameter count
    print("Predictions:")
    print(predictions)
    print("Output shape:", predictions.shape)

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print("Trainable parameters:", total_parameters)
