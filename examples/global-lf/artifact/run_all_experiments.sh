#!/bin/bash

# Script to run a batch of Python experiment files

start_time=$(date +%s)

# List of Python files to execute
files=(
	"2d_poly_1.py"
	# "2d_poly_2.py"
	# "2d_poly_3.py"
	# "2d_poly_4.py"
	# "3d_lorenz.py"
	# "4d_poly.py"
	"6d_poly.py"
	# "2d_poly_lasalle_1.py"
	# "2d_poly_lasalle_2.py"
	# "2d_poly_lasalle_3.py"
	# "instability.py"
)

mkdir -p ./results

# Remove specified result files if they exist
results_files=(
	"./results/lyap_experiment_results.csv"
	"./results/lyap_experiment_results.tex"
	"./results/lasalle_experiment_results.csv"
	"./results/lasalle_experiment_results.tex"
	"./results/instability_experiment_results.csv"
	"./results/instability_experiment_results.tex"
)

echo "Cleaning up previous result files..."
for result_file in "${results_files[@]}"
do
	if [ -f "$result_file" ]; then
		rm "$result_file"
		echo "Removed $result_file"
	fi
done

# Loop through each file and run it
for file in "${files[@]}"
do
	echo "______________________________________________________________________________________________________________________________________________________"
	echo "Running $file..."
	echo "______________________________________________________________________________________________________________________________________________________"
	python "$file"  # Use python3 if necessary
	if [ $? -ne 0 ]; then
		echo "Error occurred while running $file. Exiting."
		exit 1
	fi
done

# Generate LaTeX tables
echo "Generating LaTeX tables from CSV files..."
python generate_tex_tables.py

echo "All experiments completed successfully."

end_time=$(date +%s)
elapsed=$((end_time - start_time))
echo "Total run time: $elapsed seconds"
