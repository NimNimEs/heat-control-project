# 1D Heat Control in Python

A simplified baseline inspired by my undergraduate thesis on optimal heat control. The goal is to choose a time-dependent heater schedule that brings a rod's final temperature close to a target profile while penalizing large heater settings. This demo is not a full reproduction of the thesis.

## Method

- Cell-centered finite volumes in space and Crank–Nicolson in time.
- A discrete adjoint to compute the objective gradient, checked against central finite differences at the first and last time steps.
- SciPy's L-BFGS-B to optimize the heater schedule within bounds.

## Run the experiment

Tested with Python 3.13. From the project folder, run:
```bash
python -m pip install -r requirements.txt
python heat_optimize_demo.py
```

   ## Run the tests
```bash
   python -m unittest -v test_heat_optimize_demo
   
```

   The tests compare the simulated final temperature against the exact solution
   and check the adjoint gradient against central finite differences at three
   time steps. They run without opening any plots.

   ![Final temperature compared with the target](figures/final_temperature.png)

   ![Optimized heater schedule compared with the second-half baseline](figures/heater_schedule.png)
