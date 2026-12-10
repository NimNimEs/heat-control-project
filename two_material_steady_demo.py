import numpy as np
from scipy.linalg import expm

interface = 0.5
k_left, k_right = 1.0, 4.0
t_left, t_right = 1.0, 0.0

resistance_left = interface / k_left
resistance_right = (1.0 - interface) / k_right
heat_flux = (t_left - t_right) / (resistance_left + resistance_right)

t_interface = t_left - heat_flux * resistance_left


def exact_temperature(x):
    """Evaluate the steady-state temperature at positions along the rod."""
    x = np.asarray(x)
    left_profile = t_left - heat_flux * x / k_left
    right_profile = t_interface - heat_flux * (x - interface) / k_right
    return np.where(x <= interface, left_profile, right_profile)

def interior_face_conductance(conductivity, dx):
    resistance = dx / (2 * conductivity[:-1]) + dx / (2 * conductivity[1:])
    return 1.0 / resistance


def interior_face_flux(temperature, conductivity, dx):
    conductance = interior_face_conductance(conductivity, dx)
    return conductance * (temperature[:-1] - temperature[1:])


def assemble_heat_balance(conductivity, dx, left_temperature, right_temperature):
    """Build the conductance matrix and the boundary forcing vector."""
    n = len(conductivity)
    matrix = np.zeros((n, n))
    rhs = np.zeros(n)
    

    for i, g in enumerate(interior_face_conductance(conductivity, dx)):
        # Face i connects cells i and i + 1.
        matrix[i, i] += g
        matrix[i + 1, i + 1] += g
        matrix[i, i + 1] -= g
        matrix[i + 1, i] -= g

    # Known boundary temperatures contribute to the right-hand side.
    g_left = 2 * conductivity[0] / dx
    g_right = 2 * conductivity[-1] / dx
    matrix[0, 0] += g_left
    matrix[-1, -1] += g_right
    rhs[0] += g_left * left_temperature
    rhs[-1] += g_right * right_temperature

    return matrix, rhs

def solve_steady_temperature(conductivity, dx, left_temperature, right_temperature):
    matrix, rhs = assemble_heat_balance(
        conductivity, dx, left_temperature, right_temperature
    )
    return np.linalg.solve(matrix, rhs)

def simulate_transient(
    initial, conductivity, dx, left_temperature, right_temperature, dt, steps,
    heater_schedule=None,
):
    """Return the cell temperatures after the specified number of time steps."""
    matrix, rhs = assemble_heat_balance(
        conductivity, dx, left_temperature, right_temperature
    )
    capacity = dx * np.eye(len(conductivity))

    left = capacity + 0.5 * dt * matrix
    right = capacity - 0.5 * dt * matrix

    if heater_schedule is None:
        heater_schedule = np.zeros(steps)
    else:
        heater_schedule = np.asarray(heater_schedule, dtype=float)
        if heater_schedule.shape != (steps,):
            raise ValueError("Provide one heater setting per time step.")

    temperature = np.array(initial, dtype=float, copy=True)
    for strength in heater_schedule:
        forcing = rhs + dx * strength
        temperature = np.linalg.solve(left, right @ temperature + dt * forcing)

    return temperature


if __name__ == "__main__":
    print(f"Heat flux: {heat_flux:.6f}")
    print("Temperatures at left end, interface, right end:")
    print(np.round(exact_temperature([0.0, interface, 1.0]), 6))
    n = 10  # An even number puts the material interface on a cell face.
    dx = 1.0 / n
    centers = (np.arange(n) + 0.5) * dx
    conductivity = np.where(centers < interface, k_left, k_right)

    fluxes = interior_face_flux(exact_temperature(centers), conductivity, dx)
    interface_face = n // 2 - 1

    print(f"Computed interface flux: {fluxes[interface_face]:.6f}")
    print(f"Maximum interior flux error: {np.max(np.abs(fluxes - heat_flux)):.2e}")

    numerical = solve_steady_temperature(conductivity, dx, t_left, t_right)
    temperature_error = np.max(np.abs(numerical - exact_temperature(centers)))

    numerical_fluxes = interior_face_flux(numerical, conductivity, dx)
    flux_error = np.max(np.abs(numerical_fluxes - heat_flux))

    print(f"Maximum numerical temperature error: {temperature_error:.2e}")
    print(f"Maximum numerical interior flux error: {flux_error:.2e}")

    steady = exact_temperature(centers)
    after = simulate_transient(
        steady, conductivity, dx, t_left, t_right, dt=0.001, steps=100
    )
    drift = np.max(np.abs(after - steady))
    print(f"Maximum drift from steady state: {drift:.2e}")

    cold = np.zeros_like(centers)
    final_time = 0.02
    matrix, _ = assemble_heat_balance(conductivity, dx, t_left, t_right)

    # Exact in time for this fixed finite-volume grid.
    reference = steady + expm(-final_time * matrix / dx) @ (cold - steady)

    errors = []
    for time_step in (0.001, 0.0005):
        numerical = simulate_transient(
            cold, conductivity, dx, t_left, t_right,
            dt=time_step, steps=round(final_time / time_step),
        )
        error = np.max(np.abs(numerical - reference))
        errors.append(error)
        print(f"dt = {time_step:g}: maximum time-stepping error = {error:.3e}")

    print(f"Error ratio (coarse / fine): {errors[0] / errors[1]:.2f}")

    dt = 0.0005
    steps = 40
    strength = 5.0
    schedule = np.full(steps, strength)

    heated = simulate_transient(
        steady, conductivity, dx, t_left, t_right, dt, steps,
        heater_schedule=schedule,
    )

    matrix, boundary_forcing = assemble_heat_balance(
        conductivity, dx, t_left, t_right
    )
    heated_steady = np.linalg.solve(matrix, boundary_forcing + dx * strength)
    reference = heated_steady + expm(-(steps * dt) * matrix / dx) @ (
        steady - heated_steady
    )

    error = np.max(np.abs(heated - reference))
    print(f"Maximum error with constant heating: {error:.3e}")




