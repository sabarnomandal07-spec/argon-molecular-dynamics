import unittest

import argon


class PhysicsTests(unittest.TestCase):
    def test_force_is_minus_the_slope_of_energy(self):
        box, h = 10.0, 1e-6

        def energy(x):
            return argon.forces([[0, 0, 0], [x, 0, 0]], box)[1]

        force = argon.forces([[0, 0, 0], [1.3, 0, 0]], box)[0][1][0]
        slope = (energy(1.3 + h) - energy(1.3 - h)) / (2 * h)
        self.assertAlmostEqual(force, -slope, places=5)

    def test_force_is_zero_at_the_energy_minimum(self):
        force = argon.forces([[0, 0, 0], [2 ** (1 / 6), 0, 0]], 10.0)[0]
        self.assertAlmostEqual(force[0][0], 0.0, places=10)

    def test_short_run_conserves_momentum_and_energy(self):
        result = argon.simulate(equilibration=100, production=100)
        for component in result["momentum"]:
            self.assertAlmostEqual(component, 0.0, places=8)
        self.assertLess(result["energy_fluctuation"], 0.01)


if __name__ == "__main__":
    unittest.main()
