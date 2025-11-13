import sympy as sp
import numpy as np
import lyznet

lyznet.utils.set_random_seed(47)

x1, x2 = sp.symbols('x1 x2')
symbolic_vars = (x1, x2)

f = [x2, 19.6*sp.sin(x1) - 4.0*x2]
g = [0, 40.0]

# --- domain with box constraints ---
domain = [[-3.14/2, 3.14/2],   # angle constraint
          [-10.0, 10.0]]        # angular velocity constraint

sys_name = f"pendulum_clbf"

system = lyznet.ControlAffineSystem(f, g, domain, sys_name)

# --- forming constraints
h_sympy = []
# (optional) also add domain faces as constraints:
h_sympy = lyznet.add_domain_constraints(h_sympy, symbolic_vars, domain)

# --- build exact/soft versions of h (safe set = {h<1}; we shade h≥1 as unsafe) ---
tau = 10.0
h_numpy, h_softmax_numpy, h_softmax_sympy = lyznet.build_constraints(
    h_sympy, symbolic_vars, tau=tau
    )

# update system name for file saving
system.name = f"{system.name}_tau={tau}"

lyznet.z3_global_quadratic_clf_verifier(system)

c1_P = lyznet.local_stabilization_verifier(system, h=h_sympy) 
c2_P = lyznet.quadratic_clf_verifier(system, c1_P, h=h_sympy) 

# --- CBF boundary verification on h=1 (dReal) ---
verified, cex = lyznet.cbf_verifier(system, h_softmax_sympy)

if not verified:
    h_numpy, h_softmax_numpy, h_softmax_sympy = lyznet.cegis_softmax_constraint(
     system, symbolic_vars, domain, tau, h_sympy, max_iters=5, angle_deg=1e-4)

# verify CBF-CLF compatibility 
eps, scale = lyznet.compatible_quadratic_clf_verifier(
    system, h_softmax_sympy, band=True)

# find stationary pt of h (a non-zero stationary pt meaning h can't be a CLF)
lyznet.seek_softmax_gradient(h_softmax_sympy, (x1, x2), domain, tau=tau, runs=3)


# create patched clbf from V and h
def V_numpy(x):
    X = np.atleast_2d(x)
    return np.sum((X @ system.P) * X, axis=1)


patched_clbf_numpy = lyznet.utils.make_patched_clbf_numpy(
    V_numpy, h_softmax_numpy, eps, scale
    )

u_func_numpy = lyznet.utils.u_func_numpy_from_sontag_numpy(
    system, patched_clbf_numpy)

system.closed_loop_f_numpy = lyznet.get_closed_loop_f_numpy(
    system, system.f_numpy_vectorized, system.g_numpy_vectorized, u_func_numpy
)

# use a slightly larger domain for plotting/simulation
system.domain = [[x[0] - 2, x[1] + 2] for x in domain]
lyznet.plot_V(system, 
              model_path=f"results/{system.name}",
              phase_portrait=True,
              plot_trajectories=True,
              plot_control=True,
              u_func=u_func_numpy,
              V_list=[patched_clbf_numpy], 
              c_lists=[[1]], 
              h=h_numpy, 
              surface_func=patched_clbf_numpy,
              barrier=patched_clbf_numpy,
              title_surface="Patched CLBF",
              title_contour="Phase Portrait",
              T=10, N=50, method='LSODA'
              )
