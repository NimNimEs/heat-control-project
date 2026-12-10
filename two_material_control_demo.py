import numpy as np

import two_material_steady_demo as rod

from scipy.optimize import minimize

n = 10
dx = 1.0 / n
centers = (np.arange(n) + 0.5) * dx
conductivity = np.where(centers < rod.interface, rod.k_left, rod.k_right)

dt = 0.0005
steps = 40
initial = rod.exact_temperature(centers)
target = initial + 0.05 * np.sin(np.pi * centers)
beta = 0.001


def objective_terms(schedule):
    final_temperature = rod.simulate_transient(
        initial, conductivity, dx, rod.t_left, rod.t_right,
        dt=dt, steps=steps, heater_schedule=schedule,
    )
    error = final_temperature - target
    tracking_cost = 0.5 * dx * np.sum(error**2)
    heater_cost = 0.5 * beta * dt * np.sum(schedule**2)
    return tracking_cost, heater_cost

def objective(schedule):
    tracking_cost, heater_cost = objective_terms(schedule)
    return tracking_cost + heater_cost


def finite_difference_component(schedule, index, epsilon=1e-3):
    """Estimate the objective derivative for one heater setting."""
    plus = schedule.copy()
    minus = schedule.copy()
    plus[index] += epsilon
    minus[index] -= epsilon
    return (objective(plus) - objective(minus)) / (2.0 * epsilon)

def adjoint_gradient(schedule):
    """Return the objective derivative with respect to each heater setting."""
    final_temperature = rod.simulate_transient(
        initial, conductivity, dx, rod.t_left, rod.t_right,
        dt=dt, steps=steps, heater_schedule=schedule,
    )

    matrix, _ = rod.assemble_heat_balance(
        conductivity, dx, rod.t_left, rod.t_right
    )
    capacity = dx * np.eye(n)
    left = capacity + 0.5 * dt * matrix
    right = capacity - 0.5 * dt * matrix

    # The tracking cost depends only on the final temperature.
    adjoint = dx * (final_temperature - target)
    gradient = np.empty(steps)

    for index in range(steps - 1, -1, -1):
        weights = np.linalg.solve(left.T, adjoint)
        gradient[index] = dt * dx * np.sum(weights) + beta * dt * schedule[index]
        adjoint = right.T @ weights

    return gradient

def optimize_schedule():
    """Find a heater schedule with each setting between 0 and 5."""
    return minimize(
        objective,
        x0=np.full(steps, 2.5),
        jac=adjoint_gradient,
        method="L-BFGS-B",
        bounds=[(0.0, 5.0)] * steps,
        options={"gtol": 1e-10, "ftol": 1e-14, "maxiter": 500},
    )

def save_comparison_figure(second_half, optimized):
    """Save the heater schedules and final temperature profiles."""
    import matplotlib.pyplot as plt

    time_edges = dt * np.arange(steps + 1)
    fig, (ax_schedule, ax_temperature) = plt.subplots(
        1, 2, figsize=(10, 4), layout="constrained"
    )

    for label, schedule, color in (
        ("Second-half heating", second_half, "tab:orange"),
        ("Optimized", optimized, "tab:blue"),
    ):
        ax_schedule.stairs(
            schedule, time_edges, baseline=None, label=label, color=color
        )

        final = rod.simulate_transient(
            initial, conductivity, dx, rod.t_left, rod.t_right,
            dt=dt, steps=steps, heater_schedule=schedule,
        )
        ax_temperature.plot(centers, final, "o-", label=label, color=color)

    ax_temperature.plot(centers, target, "k--", label="Target")
    ax_temperature.axvline(
        rod.interface, color="0.5", linestyle=":", label="Material interface"
    )

    ax_schedule.set(xlabel="Time", ylabel="Heater strength", title="Heater schedules")
    ax_schedule.set_xticks(np.linspace(time_edges[0], time_edges[-1], 5))
    ax_temperature.set(
        xlabel="Position", ylabel="Temperature", title="Final temperature profiles"
    )

    for ax in (ax_schedule, ax_temperature):
        ax.legend()
        ax.grid(alpha=0.25)

    filename = "two_material_control_comparison.png"
    fig.savefig(filename, dpi=200)
    plt.close(fig)
    print(f"Saved {filename}")


if __name__ == "__main__":
    second_half = np.zeros(steps)
    second_half[steps // 2:] = 5.0

    schedules = {
        "Off": np.zeros(steps),
        "On in second half": second_half,
        "Always on": np.full(steps, 5.0),
    }

    for name, schedule in schedules.items():
        print(f"{name}: {objective(schedule):.6e}")

        trial = np.full(steps, 2.5)
    for index in (0, steps - 1):
        slope = finite_difference_component(trial, index)
        print(f"Step {index}: finite-difference slope = {slope:+.6e}")

        finite_difference = np.array([
        finite_difference_component(trial, index)
        for index in range(steps)
    ])
    adjoint = adjoint_gradient(trial)

    max_error = np.max(np.abs(adjoint - finite_difference))
    print(f"Maximum adjoint vs. finite-difference error: {max_error:.3e}")
    np.testing.assert_allclose(adjoint, finite_difference, rtol=0, atol=1e-10)
    print("Adjoint gradient check passed.")
    result = optimize_schedule()
    print(f"Optimizer success: {result.success}")
    print(f"Optimizer message: {result.message}")

    if not result.success:
        raise RuntimeError(f"Optimization failed: {result.message}")

    baseline_cost = objective(second_half)
    improvement = 100.0 * (baseline_cost - result.fun) / baseline_cost

    print(f"Optimized objective: {result.fun:.6e}")
    print(f"Reduction vs. second-half heating: {improvement:.2f}%")
    print(f"Heater range: {result.x.min():.3f} to {result.x.max():.3f}")

    for name, schedule in (
        ("Second-half heating", second_half),
        ("Optimized", result.x),
    ):
        tracking, penalty = objective_terms(schedule)
    print(f"{name}: tracking = {tracking:.6e}, heater penalty = {penalty:.6e}")
    
    save_comparison_figure(second_half, result.x)



