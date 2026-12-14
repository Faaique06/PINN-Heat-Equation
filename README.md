\# Physics-Informed Neural Networks for the 1D Heat Equation



A comparative study of Physics-Informed Neural Networks (PINNs) and conventional numerical methods for solving the one-dimensional heat equation.



\## Overview



This project implements and evaluates Physics-Informed Neural Networks (PINNs) for solving the one-dimensional heat equation.



Three approaches are investigated:



1\. \*\*Finite Difference Method (FDM):\*\* A conventional numerical solver using the explicit FTCS scheme.

2\. \*\*Soft-Constraint PINN:\*\* A neural network trained using a composite loss function incorporating the governing PDE, initial condition, and boundary conditions.

3\. \*\*Hard-Constraint PINN:\*\* A neural network architecture that satisfies the initial and boundary conditions by construction.



The predictions are evaluated against the analytical solution to investigate accuracy and the effect of enforcing physical constraints directly in the network architecture.



\## Mathematical Formulation



The one-dimensional heat equation is:



\\\[

\\frac{\\partial u}{\\partial t}

=

\\alpha \\frac{\\partial^2 u}{\\partial x^2}

\\]



where:



\- \\(u(x,t)\\) represents temperature.

\- \\(x\\) represents spatial position.

\- \\(t\\) represents time.

\- \\(\\alpha\\) is the thermal diffusivity.



\### Problem Setup



| Parameter | Value |

|---|---|

| Spatial domain | \\(x \\in \[0,1]\\) |

| Time domain | \\(t \\in \[0,1]\\) |

| Thermal diffusivity | \\(\\alpha=0.1\\) |

| Initial condition | \\(u(x,0)=\\sin(\\pi x)\\) |

| Left boundary | \\(u(0,t)=0\\) |

| Right boundary | \\(u(1,t)=0\\) |



\### Analytical Solution



For this problem, the analytical solution is:



\\\[

u(x,t)=e^{-\\alpha\\pi^2t}\\sin(\\pi x)

\\]



This solution serves as the reference for evaluating the numerical and neural network predictions.



\## Methodology



\### 1. Finite Difference Method



The explicit Forward-Time Central-Space (FTCS) method is implemented as a numerical baseline.



The discretized update equation is:



\\\[

u\_i^{n+1}

=

u\_i^n+

r(u\_{i+1}^n-2u\_i^n+u\_{i-1}^n)

\\]



where:



\\\[

r=\\frac{\\alpha\\Delta t}{(\\Delta x)^2}

\\]



For stability of the explicit scheme:



\\\[

r\\leq 0.5

\\]



The experiment uses a stability parameter of \\(r=0.4\\).



\### 2. Soft-Constraint PINN



The soft-constraint PINN approximates the solution using a fully connected neural network.



The network takes spatial position and time as inputs:



\\\[

(x,t)\\rightarrow u\_\\theta(x,t)

\\]



The governing PDE is incorporated into the training process through automatic differentiation.



The physics residual is:



\\\[

f\_\\theta(x,t)=

\\frac{\\partial u\_\\theta}{\\partial t}

\-

\\alpha\\frac{\\partial^2u\_\\theta}{\\partial x^2}

\\]



The total loss is:



\\\[

\\mathcal{L}

=

\\mathcal{L}\_{physics}

\+

\\mathcal{L}\_{initial}

\+

\\mathcal{L}\_{boundary}

\\]



The three loss components penalize violations of the governing equation, initial condition, and boundary conditions, respectively.



\### 3. Hard-Constraint PINN



The hard-constraint approach incorporates the initial and boundary conditions directly into the network output.



The implemented transformation is:



\\\[

u\_\\theta(x,t)

=

\\sin(\\pi x)+tx(1-x)N\_\\theta(x,t)

\\]



where \\(N\_\\theta\\) is the underlying neural network.



This construction ensures that:



\- At \\(t=0\\), the initial condition is satisfied.

\- At \\(x=0\\), the left boundary condition is satisfied.

\- At \\(x=1\\), the right boundary condition is satisfied.



Consequently, training only requires minimizing the physics residual.



\## Neural Network Architecture



Both PINN implementations use a fully connected neural network with:



\- Input layer: 2 neurons (position and time).

\- Hidden layer 1: 32 neurons.

\- Hidden layer 2: 32 neurons.

\- Output layer: 1 neuron (temperature).

\- Activation function: Hyperbolic tangent (Tanh).



Tanh is used because its smooth derivatives are useful when computing the second-order spatial derivatives required by the heat equation.



The implementation uses PyTorch automatic differentiation to calculate the required derivatives.



\## Experimental Configuration



| Setting | Soft PINN | Hard PINN |

|---|---:|---:|

| Hidden layers | 2 | 2 |

| Neurons per hidden layer | 32 | 32 |

| Activation | Tanh | Tanh |

| Optimizer | Adam | Adam |

| Learning rate | 0.001 | 0.001 |

| Training epochs | 3000 | 3000 |

| Physics collocation points | 500 | 500 |

| Random seed | 42 | 42 |



The soft PINN additionally uses 200 initial-condition points and 200 boundary-condition points.



The FDM solver uses 101 spatial grid points and 2501 time levels.



\## Results



All three methods are evaluated against the analytical solution.



\### Quantitative Comparison



| Metric | Original PINN | Hard PINN | FDM |

|---|---:|---:|---:|

| MAE | 6.9905 × 10⁻⁴ | 1.4133 × 10⁻⁴ | 1.9078 × 10⁻⁵ |

| RMSE | 8.8479 × 10⁻⁴ | 1.7626 × 10⁻⁴ | 2.2934 × 10⁻⁵ |

| Maximum Error | 6.6280 × 10⁻³ | 4.3160 × 10⁻⁴ | 4.2362 × 10⁻⁵ |

| Relative L2 Error | 0.1904% | 0.03793% | 0.004935% |



\### Key Observations



1\. The hard-constraint PINN achieved lower errors across all four evaluation metrics compared with the original soft-constraint PINN.

2\. Its relative L2 error decreased by approximately 80.1% compared with the original PINN.

3\. The FDM solver achieved the lowest error in this experiment.

4\. The hard-constraint PINN satisfied the initial and boundary conditions by construction, reducing the need for penalty-based enforcement.

5\. The largest error in the original PINN occurred near the space-time boundary, while the hard PINN's maximum error occurred in the interior of the domain.



These observations apply to the tested configurations and should not be interpreted as universal performance rankings.



\## Visualizations



The following figures are generated by the project.



\### Analytical Heat Equation Solution



!\[Analytical heat solution](visualizations/analytical\_solution.png)



\### PINN Training Loss



!\[PINN training loss](visualizations/training\_loss.png)



\### Final Temperature Profile Comparison



!\[Final temperature comparison](visualizations/final\_temperature\_comparison.png)



\### Three-Method Absolute Error Comparison



!\[Three-method error comparison](visualizations/three\_method\_error\_comparison.png)



\### Temperature Evolution at the Rod Centre



!\[Centre temperature comparison](visualizations/centre\_temperature\_comparison.png)



\### PINN Predicted Temperature



!\[PINN predicted temperature](visualizations/pinn\_solution.png)



\### PINN Absolute Error



!\[PINN absolute error](visualizations/pinn\_error.png)



\## Project Structure



```text

PINN-Heat-Equation/

│

├── src/

│   ├── \_\_init\_\_.py

│   ├── network.py

│   ├── pinn.py

│   ├── fdm.py

│   ├── train.py

│   └── train\_hard.py

│

├── experiments/

│   ├── 01\_tensors.py

│   ├── 02\_autograd.py

│   ├── 03\_second\_derivative.py

│   ├── 04\_validate\_fdm.py

│   ├── 05\_evaluate\_pinn.py

│   ├── 06\_visualize.py

│   ├── 07\_test\_hard\_constraints.py

│   ├── 08\_compare\_models.py

│   └── 09\_final\_visualizations.py

│

├── results/

│   ├── evaluation\_data.npz

│   ├── hard\_evaluation\_data.npz

│   ├── training\_history.csv

│   ├── hard\_training\_history.csv

│   ├── pinn\_heat\_model.pth

│   └── pinn\_hard\_model.pth

│

├── visualizations/

│

├── requirements.txt

├── .gitignore

└── README.md

```



\## Installation and Usage



\### Requirements



\- Python 3.13

\- PyTorch

\- NumPy

\- Matplotlib

\- Pandas

\- SciPy



\### 1. Clone the Repository



```bash

git clone https://github.com/YOUR\_USERNAME/PINN-Heat-Equation.git

cd PINN-Heat-Equation

```



\### 2. Create a Virtual Environment



```bash

python -m venv .venv

```



Activate it on Windows:



```cmd

.venv\\Scripts\\activate.bat

```



\### 3. Install Dependencies



```bash

pip install -r requirements.txt

```



\### 4. Run the FDM Solver



```bash

python -m src.fdm

```



\### 5. Train the Soft-Constraint PINN



```bash

python -m src.train

```



\### 6. Train the Hard-Constraint PINN



```bash

python -m src.train\_hard

```



\### 7. Evaluate and Compare



Run the experiment scripts from the project root:



```bash

python experiments/04\_validate\_fdm.py

python experiments/05\_evaluate\_pinn.py

python experiments/07\_test\_hard\_constraints.py

python experiments/08\_compare\_models.py

python experiments/09\_final\_visualizations.py

```



\## Limitations



\- The study investigates a one-dimensional heat equation with a known analytical solution.

\- Results are based on one training run per PINN configuration.

\- Sensitivity to random seeds, network architectures, collocation-point distributions, and loss weights has not yet been systematically investigated.

\- The FDM and PINN approaches use different numerical representations and computational procedures.

\- The experiments do not establish that PINNs are more accurate or computationally efficient than conventional numerical solvers.



\## Future Work



Potential extensions include:



\- Evaluating sensitivity to different random seeds.

\- Investigating the influence of collocation-point density.

\- Comparing different neural network architectures.

\- Studying loss weighting and optimization strategies.

\- Extending the implementation to two-dimensional heat equations.

\- Investigating inverse problems and parameter estimation.

\- Exploring more complex PDEs without readily available analytical solutions.



\## Technologies Used



\- Python

\- PyTorch

\- NumPy

\- SciPy

\- Pandas

\- Matplotlib



\## Author



Faaique\_06



B.Tech Computer Science and Engineering



Interests: Scientific Machine Learning, Physics-Informed Neural Networks, AI for Science, and Computational Physics.



