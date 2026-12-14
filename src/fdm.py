
import numpy as np


def solve_heat_fdm(alpha=0.1, length=1.0, total_time=1.0, nx=101, nt=2500):

    # Calculate the spatial and time step sizes
    dx = length / (nx - 1)
    dt = total_time / nt

    # Calculate the stability parameter
    r = alpha * dt / (dx ** 2)

    # Stop if the explicit numerical method is unstable
    if r > 0.5:
        raise ValueError("Unstable FDM settings: reduce dt or increase nt.")

    # Create arrays of spatial and temporal coordinates
    x = np.linspace(0, length, nx)
    t = np.linspace(0, total_time, nt + 1)

    # Store temperature at every position and time
    u = np.zeros((nt + 1, nx))

    # Apply the initial condition: sin(pi*x)
    u[0, :] = np.sin(np.pi * x)

    # Enforce zero temperature at both endpoints
    u[0, 0] = 0.0
    u[0, -1] = 0.0

    # Advance the solution through time
    for n in range(nt):

        # Update all interior spatial points using FTCS
        u[n + 1, 1:-1] = (
            u[n, 1:-1]
            + r * (
                u[n, 2:]
                - 2 * u[n, 1:-1]
                + u[n, :-2]
            )
        )

        # Keep both boundary temperatures at zero
        u[n + 1, 0] = 0.0
        u[n + 1, -1] = 0.0

    # Return coordinates, temperature values, and stability parameter
    return x, t, u, r


# Run the numerical solver
if __name__ == "__main__":

    x, t, u, r = solve_heat_fdm()

    print("FDM completed successfully!")
    print("Temperature array shape:", u.shape)
    print("Stability parameter:", r)
    print("Initial centre temperature:", u[0, 50])
    print("Final centre temperature:", u[-1, 50])
