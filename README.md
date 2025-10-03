# LyZNet: Automating Lyapunov Analysis with Learning and Formal Verification

LyZNet is a python tool for training and verifying neural **Ly**apunov functions by solving **Z**ubov's partial differential equation (PDE) using physics-informed neural **net**works (PINN). It is built upon PyTorch for training neural networks and the numerical satisfiability module theories (SMT) solver [dReal](https://github.com/dreal/dreal4) for verification.  

Initially [published in HSCC'24](https://doi.org/10.1145/3641513.3650134), the main functionality of LyZNet is to perform stability analysis using neural Lyapunov functions and provide region-of-attraction estimates in terms of sublevel sets of these neural Lyapunov functions. The results are formally verified by the SMT solver dReal.  

LyZNet has since been extended to broadly support automatic verification and synthesis of Lyapunov functions for stability analysis and control design. Usage and case studies can be found in [`/examples`](https://git.uwaterloo.ca/hybrid-systems-lab/lyznet/-/tree/develop/examples).


## Installation

Installation and testing were conducted using Python 3 (version 3.7 or higher).

0. **(Optional but recommended) Create a virtual environment:**
   ```bash
   python3 -m venv .lyznet-venv
   source .lyznet-venv/bin/activate
   ```

1. **Install the project:**
    Navigate to the root folder of this project and run the following command to install it locally:
    ```bash 
    pip install -e .
    ```
    
2. **Install dreal4:**
   Follow the instructions [here](https://github.com/dreal/dreal4) to install dreal4, including its python binding. 

3. **Install other required packages:**
   You can install the following and any additionally required Python packages using pip:
   ```bash
   pip install torch numpy scipy sympy matplotlib joblib tqdm dreal pandas z3
   ```
   
## Usage

You can run any example file directly using Python. For example, to run `example.py`, use the following command:
```bash
python example.py
```

## Reference 

LyZNet was published as a tool paper in HSCC'24:

BibTeX:
```bibtex
@inproceedings{liu2024tool,
  title={{LyZNet}: A lightweight python tool for learning and verifying neural {L}yapunov functions and regions of attraction},
  author={Liu, Jun and Meng, Yiming and Fitzsimmons, Maxwell and Zhou, Ruikun},
  booktitle={Proceedings of the 27th ACM International Conference on Hybrid Systems: Computation and Control},
  pages={1--8},
  year={2024}
}
