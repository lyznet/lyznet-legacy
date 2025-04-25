import time
import csv
import lyznet

z3_timeout = 60  # 60 second


def run_experiments(system, terms, sys_name, csv_file="./results/lasalle_experiment_results.csv"):
    """Run synthesis methods for a given system and save results to CSV and LaTeX files."""
    
    # Define synthesis methods
    methods = {
        "Z3-Complete-SR": lambda: lyznet.z3_global_lf_synthesis(system, terms, symbolic_reduction=True, time_out=z3_timeout),
        "Z3-Complete-SR-LaSalle": lambda: lyznet.z3_global_lf_synthesis(system, terms, symbolic_reduction=True, LaSalle=True, time_out=z3_timeout),
        "LP-CEGIS-SR": lambda: lyznet.LP_global_lf_synthesis(system, terms, num_samples=3000, CEGIS=True, symbolic_reduction=True, time_out=z3_timeout),
        "LP-CEGIS-SR-LaSalle": lambda: lyznet.LP_global_lf_synthesis(system, terms, num_samples=3000, CEGIS=True, symbolic_reduction=True, LaSalle=True, time_out=z3_timeout),
        "Z3-CEGIS-SR": lambda: lyznet.z3_cegis_global_lf_synthesis(system, terms, num_samples=300, symbolic_reduction=True, time_out=z3_timeout), 
        "Z3-CEGIS-SR-LaSalle": lambda: lyznet.z3_cegis_global_lf_synthesis(system, terms, num_samples=300, symbolic_reduction=True, LaSalle=True, time_out=z3_timeout)
    }

    results = []
    for method_name, method in methods.items():
        lyznet.utils.set_random_seed(123)  # Reset seed for consistency
        start_time = time.time()
        try:
            V = method()
            elapsed_time = time.time() - start_time
            status = "success" if V is not None else "no solution"
            results.append([sys_name, method_name, status, elapsed_time, V])
        except Exception as e:
            elapsed_time = time.time() - start_time
            results.append([sys_name, method_name, f"failed ({str(e)})", elapsed_time, None])

    # Append results to CSV, saving V only for successful runs
    with open(csv_file, mode="a", newline="") as file:
        writer = csv.writer(file)
        for result in results:
            sys_name, method_name, status, time_taken, V = result
            writer.writerow([sys_name, method_name, status, time_taken, str(V) if status == "success" else ""])
