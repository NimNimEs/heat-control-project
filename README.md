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
## Two-material extension

Run `python two_material_control_demo.py` to compare prescribed heater
schedules with a schedule optimized by L-BFGS-B using a discrete adjoint.

This simplified benchmark uses a two-material rod with fixed end
temperatures, unit volumetric heat capacity, and a spatially uniform
heater whose strength varies over time. The objective combines
final-temperature tracking and a squared-heater penalty.

For the included setup, optimization reduced the combined objective
by 58.34% relative to second-half heating. Both objective terms
decreased. The squared-heater penalty is not a measure of energy use.

Run `python -m unittest discover -v` to verify the steady solution,
transient accuracy, heater timing, adjoint gradient, and optimization
benchmark. This extension is not a full reproduction of the thesis.

   ## Run the tests
```bash
   python python -m unittest discover -v
   
```

   The tests compare the simulated final temperature against the exact solution
   and check the adjoint gradient against central finite differences at three
   time steps. They run without opening any plots.

   ![Final temperature compared with the target](figures/final_temperature.png)

   ![Optimized heater schedule compared with the second-half baseline](figures/heater_schedule.png)

   ![Heater schedules and final temperature profiles for the two-material rod](two_material_control_comparison.png)

The optimized schedule reduced the combined objective by 58.34% relative to
second-half heating. Both the final-temperature tracking error (as measured
by the tracking cost) and the squared-heater penalty decreased. The penalty
is not a direct measure of energy use.

Regenerate this figure with `python two_material_control_demo.py`.

