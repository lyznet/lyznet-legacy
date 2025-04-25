import sympy as sp
import lyznet
from lyap_experiments import run_experiments

# Set a random seed for reproducibility
lyznet.utils.set_random_seed(123)

# Define the system
x1, x2, x3, x4, x5, x6 = sp.symbols('x1 x2 x3 x4 x5 x6')
f = sp.Matrix([
    -x1**3 + 4 * x2**3 - 6 * x3 * x4,
    -x1 - x2 + x5**3,
    x1 * x4 - x3 + x4 * x6,
    x1 * x3 + x3 * x6 - x4**3,
    -2 * x2**3 - x5 + x6,
    -3 * x3 * x4 - x5**3 - x6
])
domain = [[-10, 10]] * 6
sys_name = "6d_poly (E7)"
system = lyznet.DynamicalSystem(f, domain, sys_name)
terms = [x1**2, x2**2, x3**2, x4**2, x5**2, x6**2, x1**4, x2**4, x3**4, x4**4, x5**4, x6**4]

# Run experiments and save results
run_experiments(system, terms, sys_name)
