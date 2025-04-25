import csv
from collections import defaultdict
import os


def csv_to_latex_table(csv_file, tex_file):
    """Convert a CSV experiment results file to a LaTeX table with runtimes or dashes."""
    
    # Initialize data structure to store results and method names in the order they appear
    results = defaultdict(dict)
    systems = []  # List to keep track of system names in their input order
    method_order = []  # List to preserve the order of methods as they appear

    # Read data from CSV file
    with open(csv_file, mode="r") as file:
        reader = csv.reader(file)
        for row in reader:
            sys_name, method_name, status, time_taken, _ = row
            runtime_display = f"{float(time_taken):.3f}" if status == "success" else "-"
            
            # Add system and method name in order if they are new
            if sys_name not in results:
                systems.append(sys_name)
            if method_name not in method_order:
                method_order.append(method_name)

            # Store runtime or dash in the results dictionary
            results[sys_name][method_name] = runtime_display

    # Write the LaTeX tabular environment
    with open(tex_file, mode="w") as file:
        # Write tabular header
        file.write("\\begin{tabular}{|l|" + "c|" * len(method_order) + "}\n\\hline\n")
        file.write(" & " + " & ".join(method_order) + " \\\\ \\hline\n")

        # Write each system row, using numeric indices only
        for i, sys_name in enumerate(systems):
            row = [str(i + 1)] + [results[sys_name].get(method, "-") for method in method_order]
            file.write(" & ".join(row) + " \\\\\n")

        # Close tabular in LaTeX format
        file.write("\\hline\n\\end{tabular}\n")


# Convert .csv to .tex files
if os.path.exists("./results/lyap_experiment_results.csv"):
    csv_to_latex_table("./results/lyap_experiment_results.csv", "./results/lyap_experiment_results.tex")

if os.path.exists("./results/lasalle_experiment_results.csv"):
    csv_to_latex_table("./results/lasalle_experiment_results.csv", "./results/lasalle_experiment_results.tex")
