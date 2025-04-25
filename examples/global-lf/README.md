# Artifact for ``Symbolic Reduction for Formal Synthesis of Global Lyapunov Functions'' (FORMATS'25)

The artifact can be accessed at the Zenodo landing page: [https://zenodo.org/record/15272621](https://zenodo.org/record/15272621)

## Requirements
- Docker (Prepared and tested with Desktop version 4.25.0 for macOS)
- Unix-like OS (tested on macOS 15.0.1)

## Quick Start
1. Download the Docker image:
   wget https://zenodo.org/record/15272621/files/lyznet-formats25.tar

2. Load the Docker image:
   docker load -i lyznet-formats25.tar

3. Run the container:
   docker run -it -v "$(pwd)/results:/lyznet/examples/results" lyznet-formats25

## Toy Example
To test the setup:
- Run: python 2d_poly_1.py

## Reproducing Results
Run the following script inside the container:
- ./run_all_experiments.sh  
- It takes approximately two hours to complete all experiments on a 2020 MacBook Pro (likely faster on newer machines). Most of the runtime is due to Z3 solver calls that do not reliably respect the specified timeouts.

### Result Mapping
- All results are saved to the ./results directory on your local machine, relative to the directory where you ran the Docker command. This directory is automatically mapped to /lyznet/examples/results inside the Docker environment.
- Expected results are also included in the `expected_results` directory.
- Files `lyap_experiment_results.csv` and `lyap_experiment_results.tex` correspond to **Table 1**.
- Files `lasalle_experiment_results.csv` and `lasalle_experiment_results.tex` correspond to **Table 2**.
- File `instability_experiment_results.tex` correspond to **Table 3** (Appendix).
- For results in Tables 1 and 2, runtime may differ from the values shown in the tables depending on the machine used. The computed Lyapunov functions (if successful) should be identical (see the Appendix of the paper).
- Percentages in Table 3 may also vary slightly due to the 1-second timeout, which can behave differently across machines. Please also note that the order of columns differs slightly from the submitted paper.

## Notes
- Internet access is only required to download the Docker image.  
- All required libraries and binaries are preinstalled in the container.
