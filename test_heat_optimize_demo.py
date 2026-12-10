import unittest

import numpy as np

import heat_optimize_demo as demo


class HeatSolverTests(unittest.TestCase):
    def test_second_half_heating_matches_exact_solution(self):
        # Use the same baseline: heater off, then set to 5.
        schedule = np.zeros(demo.steps)
        switch_step = demo.steps // 2
        schedule[switch_step:] = 5.0
        numerical = demo.simulate(schedule)

        # Evaluate the continuous exact solution at the cell centers.
        decay_rate = np.pi**2
        heating_time = (demo.steps - switch_step) * demo.dt
        amplitude = np.exp(-decay_rate * demo.final_time)
        amplitude += 5.0 / decay_rate * (1 - np.exp(-decay_rate * heating_time))
        exact = amplitude * np.sin(np.pi * demo.x)

        max_error = np.max(np.abs(numerical - exact))
        self.assertLess(max_error, 1e-4, f"Maximum error: {max_error:.3e}")
    def test_adjoint_gradient_matches_finite_differences(self):
        schedule = np.full(demo.steps, 2.5)
        epsilon = 1e-3
        gradient = demo.adjoint_gradient(schedule)

        for step in (0, demo.steps // 2, demo.steps - 1):
            with self.subTest(step=step):
                higher = schedule.copy()
                lower = schedule.copy()
                higher[step] += epsilon
                lower[step] -= epsilon

                finite_difference = (
                    demo.objective(higher) - demo.objective(lower)
                ) / (2 * epsilon)

                self.assertAlmostEqual(
                    gradient[step], finite_difference, delta=1e-10
                )

    
