import sympy as sp
import numpy as np
import lyznet
import torch

lyznet.utils.set_random_seed(123)

x1, x2, x3, x4 = sp.symbols('x1 x2 x3 x4')

# Define f (homogeneous degree 2)
f = sp.Matrix([
    x1**2 + x2 * sp.sqrt(x1**2 + x2**2 + x3**2), 
    x2**2 - x1 * sp.sqrt(x1**2 + x2**2 + x4**2),
    x3**2 + x4 * sp.sqrt(x2**2 + x3**2) - x1 * x2,
    x4**2 - x1 * x3 + sp.sqrt(x2**2 + x3**2 + x4**2)
])

# Define g (linear with some zero entries)
g = sp.Matrix([
    [x1, 0],
    [0, x2],
    [x3, x2 - x4],
    [0, x4]
])

def g_torch(x):
    N = x.shape[0]
    
    # Extract variables from the tensor
    x1 = x[:, 0].unsqueeze(1)  
    x2 = x[:, 1].unsqueeze(1)  
    x3 = x[:, 2].unsqueeze(1)  
    x4 = x[:, 3].unsqueeze(1)
    
    # Column 1 and column 2 based on g matrix
    col1 = torch.cat((x1, torch.zeros_like(x2), x3, torch.zeros_like(x4)), dim=1)
    col2 = torch.cat((torch.zeros_like(x1), x2, (x2 - x4), x4), dim=1)
    
    # Stack columns to create the final g_torch matrix
    result = torch.stack((col1, col2), dim=-1)
    
    return result

domain = [[-200, 200]] * 4
sys_name = f"4d_example"
system = lyznet.ControlAffineSystem(f, g, domain, sys_name)

c1_P = lyznet.local_stability_verifier(system)

net, u_net, model_path, model_path_u = lyznet.neural_learner(
    system, lr=0.001, num_colloc_pts=300000, max_epoch=30, layer=1, width=1, 
    loss_mode="Homo_Lyapunov_Control", g_torch=g_torch)

u = sp.Matrix(lyznet.utils.read_controller_from_HomoNet_dreal(
    u_net, system.symbolic_vars))

print("u = ", u)

f_u = lyznet.get_closed_loop_f_expr(f, g, u, system.symbolic_vars)
closed_loop_sys_name = f"{sys_name}_homo_control"

closed_loop_sys = lyznet.DynamicalSystem(f_u, domain, closed_loop_sys_name)

lyznet.neural_verifier(closed_loop_sys, net, net_type="Homo", verifier="Homo")

lyznet.plot_V(closed_loop_sys, net, model_path,  
              phase_portrait=True, c1_V = 10, c2_V = 70, 
              )
