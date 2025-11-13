import sympy 
import lyznet

lyznet.utils.set_random_seed(123)

# create system
x1, x2 = sympy.symbols('x1 x2')
mu = 1.0
f = [- x2, x1 - mu * (1 - x1**2) * x2] 
domain = [[-2.5, 2.5], [-3.5, 3.5]]
sys_name = "vdp_two_obs"
system = lyznet.DynamicalSystem(f, domain, sys_name)

print("System dynamics: x' = ", system.symbolic_f)
print("Domain: ", system.domain)

# obstacles/constraints {h_i<=1}
h_sympy = [
    1 + 1/4 - ((x1 - 1)**2 + (x2 - 1)**2) / 0.5**2,
    1 + 1/4 - ((x1 + 1)**2 + (x2 + 1)**2) / 0.5**2,
]

# build modifed f to hanlde constraints 
f_numpy, f_torch = lyznet.build_constrained_dynamics(system, h_sympy)

# Create h as max_i h_i for plotting
h_numpy, _, _ = lyznet.build_constraints(h_sympy, (x1, x2))

# verification of quadratic LF
c1_P = lyznet.local_stability_verifier(system, h=h_sympy)
c2_P = lyznet.quadratic_reach_verifier(system, c1_P, h=h_sympy)

# generate data 
data = lyznet.generate_data(system, n_samples=3000, f_numpy=f_numpy)

# train neural LF via Zubov loss
net, model_path = lyznet.neural_learner(system, data=data, lr=0.001, layer=2, 
                                        width=30, num_colloc_pts=300000, 
                                        max_epoch=20, 
                                        loss_mode="Zubov",
                                        f_torch=f_torch
                                        )

# verification of neural LF
c1_V, c2_V = lyznet.neural_verifier(system, net, c2_P, h=h_sympy)

# plot
lyznet.plot_V(system, net, model_path,
              h=h_numpy, 
              # c1_V=c1_V, 
              c2_V=c2_V, c2_P=c2_P,
              phase_portrait=True,
              title_surface="Learned LBF",
              title_contour="Verified Level Sets",
              )
