import sympy as sp
import lyznet
from lyap_experiments import run_experiments

# Set a random seed for reproducibility
lyznet.utils.set_random_seed(123)

# Define the system
x1, x2, x3, x4 = sp.symbols('x1 x2 x3 x4')
f = sp.Matrix([
    -x1 + x2**3 - 3 * x3 * x4,
    -x1 - x2**3,
    x1 * x4 - x3,
    x1 * x3 - x4**3
])
domain = [[-10, 10]] * 4
sys_name = "4d_poly (E6)"
system = lyznet.DynamicalSystem(f, domain, sys_name)
terms = [x1**2, x2**2, x3**2, x4**2, x1**4, x2**4, x3**4, x4**4]

# Run experiments and save results
run_experiments(system, terms, sys_name)
