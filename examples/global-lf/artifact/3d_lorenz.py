import sympy as sp
import lyznet
from lyap_experiments import run_experiments

# Set a random seed for reproducibility
lyznet.utils.set_random_seed(123)

# Define the system
x1, x2, x3 = sp.symbols('x1 x2 x3')
sigma, r, b = 10, 0.9999, 8 / 3
f = sp.Matrix([-sigma * x1 + sigma * x2, r * x1 - x2 - x1 * x3, -b * x3 + x1 * x2])
domain = [[-10, 10]] * 3
sys_name = "3d_lorenz (E5)"
system = lyznet.DynamicalSystem(f, domain, sys_name)
terms = [x1**2, x2**2, x3**2, x1 * x2, x2 * x3, x1 * x3]

# Run experiments and save results
run_experiments(system, terms, sys_name)
