import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import diags, eye
from scipy.sparse.linalg import factorized
from scipy.optimize import minimize
from pathlib import Path

# The rod runs from x = 0 to x = 1. Only the interior points are unknown.
n = 80
dx = 1.0 / n
x = (np.arange(n) + 0.5) * dx

dt = 0.0005
steps = 200
final_time = steps * dt

# Approximate the second spatial derivative at the interior points.
main = np.full(n, -2.0)
main[0] = main[-1] = -3.0

laplacian = diags([1, main, 1], [-1, 0, 1], shape=(n, n), dtype=float) / dx**2
identity = eye(n)
left = (identity - 0.5 * dt * laplacian).tocsc()
right = (identity + 0.5 * dt * laplacian).tocsr()
solve = factorized(left)  # Reuse the same matrix factorization at every step.

initial = np.sin(np.pi * x)
heater_shape = initial.copy()


def simulate(control):
    """Return the final temperature for a given heater schedule."""
    temperature = initial.copy()

    for strength in control:
        source = strength * heater_shape
        temperature = solve(right @ temperature + dt * source)

    return temperature


# Keep the heater off for the first half, then turn it on.
control = np.zeros(steps)
switch_step = steps // 2
control[switch_step:] = 5.0

numerical = simulate(control)

# The initial heat decays for the whole run.
# The heater contributes only during the second half.
heating_time = (steps - switch_step) * dt
initial_decay = np.exp(-np.pi**2 * final_time)
heater_contribution = 5.0 / np.pi**2 * (1 - np.exp(-np.pi**2 * heating_time))
exact = (initial_decay + heater_contribution) * initial

target = 0.60 * initial
beta = 0.001  # How strongly we penalize large heater settings.


def objective_terms(schedule):
    error = simulate(schedule) - target
    tracking_cost = 0.5 * dx * np.sum(error**2)
    heater_cost = 0.5 * beta * dt * np.sum(schedule**2)
    return tracking_cost, heater_cost


def objective(schedule):
    return sum(objective_terms(schedule))


schedules = {
    "Off": np.zeros(steps),
    "On in second half": control,
    "Always on": np.full(steps, 5.0),
}

probe = np.full(steps, 2.5)
epsilon = 1e-3


def slope_at(schedule, step):
    higher = schedule.copy()
    lower = schedule.copy()
    higher[step] += epsilon
    lower[step] -= epsilon

    return (objective(higher) - objective(lower)) / (2 * epsilon)


def adjoint_gradient(schedule):
    """Return one objective derivative per heater setting."""
    final_temperature = simulate(schedule)

    # Derivative of the tracking cost with respect to the final temperature.
    adjoint = dx * (final_temperature - target)

    # Direct derivative of the heater penalty.
    gradient = beta * dt * schedule.copy()

    for step in range(len(schedule) - 1, -1, -1):
        # The adjoint needs a solve with left.T. Here left is symmetric,
        # so we can reuse the same solver as in the forward pass.
        z = solve(adjoint)

        # Add the effect of this heater setting on the final temperature.
        gradient[step] += dt * np.dot(heater_shape, z)

        # Carry the sensitivity back to the previous temperature.
        adjoint = right.T @ z

    return gradient

def main():
    print(f"Maximum error: {np.max(np.abs(numerical - exact)):.2e}")

    for name, schedule in schedules.items():
        print(f"{name}: {objective(schedule):.6e}")

    print(f"Slope at first step: {slope_at(probe, 0):.6e}")
    print(f"Slope at last step:  {slope_at(probe, steps - 1):.6e}")

    warmer = probe.copy()
    warmer[-1] += 0.1

    print(f"Score before: {objective(probe):.9e}")
    print(f"Score after:  {objective(warmer):.9e}")

    gradient = adjoint_gradient(probe)

    for step in (0, steps - 1):
        finite_difference = slope_at(probe, step)
        difference = abs(gradient[step] - finite_difference)
        print(
            f"Step {step}: adjoint = {gradient[step]:.6e}, "
            f"finite difference = {finite_difference:.6e}, "
            f"absolute difference = {difference:.2e}"
        )

    result = minimize(
        objective,
        x0=probe.copy(),                 # Start with the heater at 2.5 throughout.
        jac=adjoint_gradient,
        method="L-BFGS-B",
        bounds=[(0.0, 5.0)] * steps,    # One bound per time step.
        options={"gtol": 1e-9, "ftol": 1e-13},
    )

    optimal_schedule = result.x
    for label, schedule in [
        ("Second half", control),
        ("Optimized", optimal_schedule),
    ]:
        tracking, heater = objective_terms(schedule)
        print(f"{label}: tracking = {tracking:.6e}, heater penalty = {heater:.6e}")

    print(f"Gap below upper bound: {5.0 - optimal_schedule.max():.6e}")
    print(f"Converged: {result.success} ({result.message})")
    print(f"Optimized score: {result.fun:.9e}")
    print(f"Second-half score: {objective(control):.9e}")

    plt.plot(x, initial, label="Initial temperature")
    plt.plot(x, numerical, label="Crank–Nicolson")
    plt.plot(x, exact, "--", label="Exact solution")
    plt.xlabel("Position along the rod")
    plt.ylabel("Temperature")
    plt.plot(x, target, ":", label="Target temperature")
    plt.plot(x, simulate(optimal_schedule), label="Optimized final temperature")
    plt.legend()

    time_edges = np.arange(steps + 1) * dt

    temperature_fig = plt.gcf()

    plt.figure()
    plt.stairs(control, time_edges, label="Second-half schedule")
    plt.stairs(optimal_schedule, time_edges, label="Optimized schedule")
    plt.xlabel("Time")
    plt.ylabel("Heater strength")
    plt.legend()
    plt.tight_layout()
    schedule_fig = plt.gcf()

    output_dir = Path(__file__).resolve().parent / "figures"
    output_dir.mkdir(exist_ok=True)

    temperature_fig.savefig(output_dir / "final_temperature.png", dpi=180, bbox_inches="tight")
    schedule_fig.savefig(output_dir / "heater_schedule.png", dpi=180, bbox_inches="tight")

    print(f"Saved both plots to: {output_dir}")

    plt.show()

if __name__ == "__main__":
   main()
