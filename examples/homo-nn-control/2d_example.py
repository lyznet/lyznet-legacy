import sympy as sp
import numpy as np
import lyznet

lyznet.utils.set_random_seed(123)

x1, x2 = sp.symbols('x1 x2')

f = sp.Matrix([x1*x2 + x1**2, x2**2 - x1*x2])
g = sp.Matrix([x1, x2])

domain = [[-200, 200]] * 2
sys_name = f"2d_example"
system = lyznet.ControlAffineSystem(f, g, domain, sys_name)

net, u_net, model_path, model_path_u = lyznet.neural_learner(
    system, lr=0.001, num_colloc_pts=300000, max_epoch=5, layer=1, width=1, 
    loss_mode="Homo_Lyapunov_Control")

u = [lyznet.utils.read_controller_from_HomoNet_dreal(u_net, system.symbolic_vars)]

print("u = ", u)

f_u = lyznet.get_closed_loop_f_expr(f, g, u, system.symbolic_vars)
closed_loop_sys_name = f"{sys_name}_homo_control"

closed_loop_sys = lyznet.DynamicalSystem(f_u, domain, closed_loop_sys_name)

lyznet.neural_verifier(closed_loop_sys, net, net_type="Homo", verifier="Homo")

lyznet.plot_V(closed_loop_sys, net, model_path, c1_V=0.7, c2_V = 7,
              phase_portrait=True
              )
