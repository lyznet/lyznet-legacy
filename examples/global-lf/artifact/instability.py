import sympy as sp
import numpy as np
import lyznet
import random
import pandas as pd
import time

z3_timeout = 1  # 1 second

lyznet.utils.set_random_seed(123)

def integer_compositions(n, k):
    """Yield all k-tuples of non-negative integers summing to n."""
    if k == 1:
        yield (n,)
    else:
        for i in range(n + 1):
            for tail in integer_compositions(n - i, k - 1):
                yield (i,) + tail

def generate_all_monomials(x, max_degree):
    """Generate all monomials of variables x up to max_degree (excluding constant term)."""
    monomials = []
    n_vars = len(x)
    for degree in range(1, max_degree + 1):
        for exponents in integer_compositions(degree, n_vars):
            monomial = 1
            for var, exp in zip(x, exponents):
                if exp != 0:
                    monomial *= var ** exp
            monomials.append(monomial)
    return monomials

def generate_random_dynamical_system(dim, max_degree, max_monomials_per_component, integer_range=(-5, 5), rational=True):
    x = sp.symbols(f'x1:{dim + 1}')
    f = []
    
    # Generate all monomials up to max_degree (excluding constant term)
    monomials_list = generate_all_monomials(x, max_degree)

    for _ in range(dim):
        terms = []
        while not terms or sum(terms) == 0:  # Regenerate terms until sum is non-zero
            terms = []
            num_monomials = random.randint(1, max_monomials_per_component)
            selected_monomials = random.sample(monomials_list, min(num_monomials, len(monomials_list)))
            for monomial in selected_monomials:
                # Generate integer or rational coefficients with random sign
                if rational:
                    denom = random.randint(1, 5)
                    coeff = sp.Rational(random.randint(*integer_range), denom)
                else:
                    coeff = random.randint(*integer_range)
                
                # Randomly flip the sign of the coefficient
                if random.choice([True, False]):
                    coeff = -coeff
                
                terms.append(coeff * monomial)
        f.append(sum(terms))  # Append non-zero sum of terms
    
    f = sp.Matrix(f)
    domain = [[-3, 3]] * dim
    print('_' * 100)
    print("Dynamics: x' = ", f)
    sys_name = f"{dim}d_poly_{max_degree}"
    
    return lyznet.DynamicalSystem(f, domain, sys_name), x

def is_non_trivially_unstable(system):
    """Check if the system has any eigenvalues with real part > 1e-7."""
    eigenvalues = np.linalg.eigvals(system.A)
    for eigval in eigenvalues:
        if np.real(eigval) > 1e-7:
            return False  # Skip this system as it is trivially unstable
    return True

def run_synthesis(system, terms):
    result = {"stable": False, "unstable": False, "stable_timeout": False, "unstable_timeout": False}

    # Stability check
    start_time = time.time()
    stability_result = lyznet.z3_global_lf_synthesis(system, terms, symbolic_reduction=True, time_out=z3_timeout)
    stable_time = time.time() - start_time
    
    if stability_result is None and stable_time >= z3_timeout:
        result["stable_timeout"] = True
    elif stability_result:
        result["stable"] = True

    # Instability check
    start_time = time.time()
    instability_result = lyznet.z3_global_instability_synthesis(system, terms, symbolic_reduction=True, time_out=z3_timeout)
    unstable_time = time.time() - start_time

    if instability_result is None and unstable_time >= z3_timeout:
        result["unstable_timeout"] = True
    elif instability_result:
        result["unstable"] = True

    return result, stable_time, unstable_time

def run_experiment(dim, max_degree, max_monomials_per_component, num_trials=100):
    stable_count = 0
    unstable_count = 0
    stable_timeout_count = 0
    unstable_timeout_count = 0
    stable_times = []
    unstable_times = []
    valid_trials = 0
    terms = generate_all_monomials(sp.symbols(f'x1:{dim + 1}'), max_degree=2)

    while valid_trials < num_trials:
        system, _ = generate_random_dynamical_system(dim, max_degree, max_monomials_per_component)
        
        # Check if system is non-trivially unstable
        if not is_non_trivially_unstable(system):
            continue  # Skip this system and generate a new one
        
        result, stable_time, unstable_time = run_synthesis(system, terms)
        valid_trials += 1  # Count only non-trivial systems

        if result["stable"]:
            stable_count += 1
            stable_times.append(stable_time)
        if result["unstable"]:
            unstable_count += 1
            unstable_times.append(unstable_time)
        if result["stable_timeout"]:
            stable_timeout_count += 1
        if result["unstable_timeout"]:
            unstable_timeout_count += 1

    # Calculate metrics
    stability_percentage = (stable_count / valid_trials) * 100
    instability_percentage = (unstable_count / valid_trials) * 100
    stable_timeout_percentage = (stable_timeout_count / valid_trials) * 100
    unstable_timeout_percentage = (unstable_timeout_count / valid_trials) * 100
    average_stable_time = round(sum(stable_times) / len(stable_times), 3) if stable_times else 0
    average_unstable_time = round(sum(unstable_times) / len(unstable_times), 3) if unstable_times else 0

    return {
        "Dimension (d)": dim,
        "Max Degree": max_degree,
        "Stability %": stability_percentage,
        "Stable Timeout %": stable_timeout_percentage,
        "Instability %": instability_percentage,
        "Unstable Timeout %": unstable_timeout_percentage,
        "Avg Stable Time (s)": average_stable_time,
        "Avg Unstable Time (s)": average_unstable_time,
        "Trials": valid_trials
    }

# Define the parameter setups you want to test, including dimension 4
setups = [
    {"dim": 2, "max_degree": 2, "max_monomials_per_component": 3},
    {"dim": 2, "max_degree": 3, "max_monomials_per_component": 3},
    {"dim": 3, "max_degree": 2, "max_monomials_per_component": 3},
    {"dim": 3, "max_degree": 3, "max_monomials_per_component": 3},
    {"dim": 4, "max_degree": 2, "max_monomials_per_component": 3},
    {"dim": 4, "max_degree": 3, "max_monomials_per_component": 3},
    {"dim": 5, "max_degree": 2, "max_monomials_per_component": 3},
    {"dim": 5, "max_degree": 3, "max_monomials_per_component": 3},
    {"dim": 6, "max_degree": 2, "max_monomials_per_component": 3},
    {"dim": 6, "max_degree": 3, "max_monomials_per_component": 3},
    {"dim": 7, "max_degree": 2, "max_monomials_per_component": 3},
    {"dim": 7, "max_degree": 3, "max_monomials_per_component": 3},
    {"dim": 8, "max_degree": 2, "max_monomials_per_component": 3},
    {"dim": 8, "max_degree": 3, "max_monomials_per_component": 3},
    {"dim": 9, "max_degree": 2, "max_monomials_per_component": 3},
    {"dim": 9, "max_degree": 3, "max_monomials_per_component": 3},
    {"dim": 10, "max_degree": 2, "max_monomials_per_component": 3},
    {"dim": 10, "max_degree": 3, "max_monomials_per_component": 3},
    # Add more configurations as needed
]

# Run experiments and collect results in a list
results = []
for setup in setups:
    result = run_experiment(
        dim=setup["dim"],
        max_degree=setup["max_degree"],
        max_monomials_per_component=setup["max_monomials_per_component"]
    )
    results.append(result)

# Convert results to a DataFrame and save to CSV
results_df = pd.DataFrame(results)
results_df.to_csv("instability_experiment_results.csv", index=False)
print(results_df)

results_df.columns = [
    "Dim (d)", "Max Deg", "Stability (\\%)", "Stable Timeout (\\%)",
    "Instability (\\%)", "Unstable Timeout (\\%)", 
    "Avg Stable Time (s)", "Avg Unstable Time (s)", "No. Systems"
]

# Define custom column alignment format
column_format = "ccllllccc" 

# Export to LaTeX with specified decimal formatting for times
results_df["Stability (\\%)"] = results_df["Stability (\\%)"].astype(float).map("{:.1f}".format)
results_df["Stable Timeout (\\%)"] = results_df["Stable Timeout (\\%)"].astype(float).map("{:.1f}".format)
results_df["Instability (\\%)"] = results_df["Instability (\\%)"].astype(float).map("{:.1f}".format)
results_df["Unstable Timeout (\\%)"] = results_df["Unstable Timeout (\\%)"].astype(float).map("{:.1f}".format)
results_df["Avg Stable Time (s)"] = results_df["Avg Stable Time (s)"].astype(float).map("{:.3f}".format)
results_df["Avg Unstable Time (s)"] = results_df["Avg Unstable Time (s)"].astype(float).map("{:.3f}".format)

# Write to LaTeX with headers and column alignment format
with open("./results/instability_experiment_results.tex", "w") as tex_file:
    tex_file.write(results_df.to_latex(index=False, header=True, escape=False, column_format=column_format))
