import sympy as sp
import numpy as np
import lyznet
import os

lyznet.utils.set_random_seed(417)

x1, x2 = sp.symbols('x1 x2')
k = [4.4142, 2.3163]
f = [x2, sp.sin(x1) - x2 - (k[0]*x1 + k[1]*x2)]
domain = [[-1.0, 1.0]] * 2

sys_name = "pendulum_linear_control"
system = lyznet.DynamicalSystem(f, domain, sys_name)

print("System dynamics: x' = ", system.symbolic_f)
print("Training ELM...")

W, b, beta, model_path = lyznet.numpy_elm_learner(
    system, num_hidden_units=1600, num_colloc_pts=3200,
    lambda_reg=0.00, test=True
)

os.makedirs("results", exist_ok=True)

np.savez_compressed(
    model_path,
    W=np.asarray(W),
    b=np.asarray(b),
    beta=np.asarray(beta),
)
print("Saved:", model_path)

lyznet.plot_V(system, elm_model=[W, b, beta], model_path=model_path,
              phase_portrait=True, c2_V=1, c1_V=0.1)
