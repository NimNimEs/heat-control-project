import unittest

import numpy as np

import two_material_control_demo as demo


class TwoMaterialControlTests(unittest.TestCase):
    def test_adjoint_matches_finite_differences(self):
        schedule = np.linspace(1.0, 4.0, demo.steps)

        expected = np.array([
            demo.finite_difference_component(schedule, index)
            for index in range(demo.steps)
        ])
        actual = demo.adjoint_gradient(schedule)

        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10)
    def test_optimizer_improves_on_second_half_heating(self):
        second_half = np.zeros(demo.steps)
        second_half[demo.steps // 2:] = 5.0

        result = demo.optimize_schedule()

        self.assertTrue(result.success, msg=str(result.message))
        self.assertEqual(result.x.shape, (demo.steps,))
        self.assertTrue(np.all((result.x >= 0.0) & (result.x <= 5.0)))

        baseline_tracking, baseline_penalty = demo.objective_terms(second_half)
        optimized_tracking, optimized_penalty = demo.objective_terms(result.x)

        self.assertLess(optimized_tracking, baseline_tracking)
        self.assertLess(optimized_penalty, baseline_penalty)


if __name__ == "__main__":
    unittest.main()
