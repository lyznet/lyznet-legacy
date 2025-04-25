import sympy as sp
import lyznet
from lasalle_experiments import run_experiments

# Set a random seed for reproducibility
lyznet.utils.set_random_seed(123)

# Define the system
x1, x2 = sp.symbols('x1 x2')
f = sp.Matrix([x2, -x1 - 7*x2**5])
domain = [[-10, 10]] * 2
sys_name = "2d_poly_lasalle_3 (E10)"
system = lyznet.DynamicalSystem(f, domain, sys_name)
terms = [x1**2, x2**2, x1**4, x2**4, x1**6, x2**6]

# Run experiments and save results
run_experiments(system, terms, sys_name)
