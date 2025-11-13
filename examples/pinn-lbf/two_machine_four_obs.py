import sympy 
import lyznet

lyznet.utils.set_random_seed()

delta = 3.141592653589793/3
x1, x2 = sympy.symbols('x1 x2')
f = [x2, -0.5*x2 - (sympy.sin(x1+delta)-sympy.sin(delta))]
domain = [[-2.0, 3.0], [-3.0, 1.5]]

sys_name = "two_machine_four_obs"
system = lyznet.DynamicalSystem(f, domain, sys_name)

print("System dynamics: x' = ", system.symbolic_f)
print("Domain: ", system.domain)


# obstacles
h_sympy = [
    1 + 1/4**2 - ((x1 - 2.0)**2 + (x2 + 1.5)**2),
    1 + 1/4**2 - ((x1 + 1.0)**2 + (x2 - 0.5)**2),
    1 + 1/4**2 - ((x1 + 1.0)**2 + (x2 + 1.5)**2),
    1 + 1/4**2 - ((x1 - delta)**2 + (x2)**2),
]

# Add box domain constraints
h_sympy = lyznet.add_domain_constraints(h_sympy, (x1, x2), domain)

# Create h as max_i h_i for plotting
h_numpy, _, _ = lyznet.build_constraints(h_sympy, (x1, x2))

# build modifed f to hanlde constraints 
f_numpy, f_torch = lyznet.build_constrained_dynamics(
    system, h_sympy, 
    )

# Call the local stability verifier
c1_P = lyznet.local_stability_verifier(system, h=h_sympy)
# Call the quadratic verifier
c2_P = lyznet.quadratic_reach_verifier(system, c1_P, h=h_sympy)

v_max = 200
# v_max = 2000
system.name = f"{sys_name}_v_max_{v_max}"

# Generate data (needed for data-augmented learner)
data = lyznet.generate_data(system, n_samples=3000, 
                            transform="exp", 
                            f_numpy=f_numpy, 
                            T=1000, 
                            v_max=v_max,  
                            )

# Call the neural lyapunov learner
net, model_path = lyznet.neural_learner(system, data=data, lr=0.001, layer=2, 
                                        width=30, num_colloc_pts=300000, 
                                        max_epoch=20, loss_mode="Zubov",
                                        transform="exp",
                                        v_max=v_max, 
                                        f_torch=f_torch
                                        )


# Call the neural lyapunov verifier
c1_V, c2_V = lyznet.neural_verifier(system, net, c2_P, h=h_sympy)

# Plot results
lyznet.plot_V(system, net, model_path, h=h_numpy,
              # c1_V=c1_V, 
              c2_V=c2_V, c2_P=c2_P,
              phase_portrait=True,
              title_surface="Learned LBF",
              title_contour="Verified Level Sets",
              )
