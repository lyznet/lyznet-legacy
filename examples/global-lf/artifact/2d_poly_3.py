import sympy as sp
import lyznet
from lyap_experiments import run_experiments

# Set a random seed for reproducibility
lyznet.utils.set_random_seed(123)

# Define the system
x1, x2 = sp.symbols('x1 x2')
f = sp.Matrix([-x1 - 1.5 * x1**2 * x2**3, -x2**3 + 0.5 * x1**3 * x2**2])
domain = [[-10, 10]] * 2
sys_name = "2d_poly_3 (E3)"
system = lyznet.DynamicalSystem(f, domain, sys_name)
terms = [x1**2, x2**2, x1 * x2]

# Run experiments and save results
run_experiments(system, terms, sys_name)
