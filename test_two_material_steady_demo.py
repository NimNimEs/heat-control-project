import unittest
import numpy as np
import two_material_steady_demo as demo
from scipy.linalg import expm

class TwoMaterialSteadyTests(unittest.TestCase):
    def test_temperature_and_flux_match_exact_solution(self):
        n = 10  # Put the material interface on a cell face.
        dx = 1.0 / n
        centers = (np.arange(n) + 0.5) * dx
        conductivity = np.where(centers < demo.interface, demo.k_left, demo.k_right)

        temperature = demo.solve_steady_temperature(
            conductivity, dx, demo.t_left, demo.t_right
        )
        np.testing.assert_allclose(
            temperature, demo.exact_temperature(centers), rtol=0, atol=1e-12
        )

        # Use the same left-to-right sign convention at every face.
        left_flux = conductivity[0] * (demo.t_left - temperature[0]) / (dx / 2)
        right_flux = conductivity[-1] * (temperature[-1] - demo.t_right) / (dx / 2)
        interior_fluxes = demo.interior_face_flux(temperature, conductivity, dx)
        all_fluxes = np.concatenate(([left_flux], interior_fluxes, [right_flux]))

        np.testing.assert_allclose(all_fluxes, demo.heat_flux, rtol=0, atol=1e-12)
    def test_crank_nicolson_is_second_order_in_time(self):
        n = 10
        dx = 1.0 / n
        centers = (np.arange(n) + 0.5) * dx
        conductivity = np.where(centers < demo.interface, demo.k_left, demo.k_right)

        cold = np.zeros_like(centers)
        steady = demo.exact_temperature(centers)
        final_time = 0.02
        matrix, _ = demo.assemble_heat_balance(
            conductivity, dx, demo.t_left, demo.t_right
        )
        reference = steady + expm(-final_time * matrix / dx) @ (cold - steady)

        errors = []
        for dt in (0.001, 0.0005):
            numerical = demo.simulate_transient(
                cold, conductivity, dx, demo.t_left, demo.t_right,
                dt=dt, steps=round(final_time / dt),
            )
            errors.append(np.max(np.abs(numerical - reference)))

        coarse_error, fine_error = errors
        self.assertLess(fine_error, 5e-5)
        self.assertAlmostEqual(coarse_error, 4 * fine_error, delta=0.2 * fine_error)
    def test_heater_schedule_is_applied_in_time_order(self):
        n = 10
        dx = 1.0 / n
        centers = (np.arange(n) + 0.5) * dx
        conductivity = np.where(centers < demo.interface, demo.k_left, demo.k_right)

        dt = 0.0005
        half_steps = 20
        matrix, boundary_forcing = demo.assemble_heat_balance(
            conductivity, dx, demo.t_left, demo.t_right
        )

        steady = demo.exact_temperature(centers)
        heated_steady = np.linalg.solve(matrix, boundary_forcing + dx * 5.0)
        equilibrium = {0.0: steady, 5.0: heated_steady}
        half_propagator = expm(-(half_steps * dt) * matrix / dx)

        for first, second in ((5.0, 0.0), (0.0, 5.0)):
            with self.subTest(first=first, second=second):
                schedule = np.repeat([first, second], half_steps)
                numerical = demo.simulate_transient(
                    steady, conductivity, dx, demo.t_left, demo.t_right,
                    dt=dt, steps=len(schedule), heater_schedule=schedule,
                )

                reference = steady.copy()
                for strength in (first, second):
                    equilibrium_now = equilibrium[strength]
                    reference = equilibrium_now + half_propagator @ (
                        reference - equilibrium_now
                    )

                np.testing.assert_allclose(numerical, reference, rtol=0, atol=5e-6)
