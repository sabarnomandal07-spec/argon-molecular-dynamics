"""Molecular dynamics of liquid argon with the Lennard-Jones potential.

Reduced units: length in sigma (3.405 angstrom), energy in epsilon
(epsilon / kB = 119.8 K), mass in argon atoms. No extra packages needed.
"""
import math
import random

EPSILON_K = 119.8          # epsilon / kB in kelvin
CUTOFF = 2.5               # ignore pairs further apart than this
SHIFT = 4 * (CUTOFF ** -12 - CUTOFF ** -6)   # makes the energy zero at the cutoff


def fcc_lattice(cells, density):
    """Start positions: 4 * cells**3 atoms on a face-centred cubic lattice."""
    n = 4 * cells ** 3
    box = (n / density) ** (1 / 3)
    a = box / cells
    basis = [(0, 0, 0), (0.5, 0.5, 0), (0.5, 0, 0.5), (0, 0.5, 0.5)]
    positions = [[(i + bx) * a, (j + by) * a, (k + bz) * a]
                 for i in range(cells) for j in range(cells) for k in range(cells)
                 for bx, by, bz in basis]
    return positions, box


def kinetic_energy(velocities):
    return 0.5 * sum(v * v for atom in velocities for v in atom)


def temperature(velocities):
    """Equipartition: KE = (3N - 3) T / 2, because total momentum is fixed."""
    return 2 * kinetic_energy(velocities) / (3 * len(velocities) - 3)


def rescale(velocities, target):
    factor = math.sqrt(target / temperature(velocities))
    for atom in velocities:
        for d in range(3):
            atom[d] *= factor


def initial_velocities(n, target, seed):
    """Random velocities with zero total momentum at the wanted temperature."""
    rng = random.Random(seed)
    velocities = [[rng.gauss(0, 1) for _ in range(3)] for _ in range(n)]
    for d in range(3):
        mean = sum(v[d] for v in velocities) / n
        for v in velocities:
            v[d] -= mean
    rescale(velocities, target)
    return velocities


def forces(positions, box, histogram=None, bin_width=0.05):
    """Return the force on every atom and the total potential energy.

    Uses the minimum image convention: each atom sees the nearest copy of
    every other atom in the periodic box. If a histogram list is given,
    pair distances are counted into it for g(r).
    """
    n = len(positions)
    result = [[0.0, 0.0, 0.0] for _ in range(n)]
    potential = 0.0
    cutoff2 = CUTOFF * CUTOFF
    for i in range(n - 1):
        xi, yi, zi = positions[i]
        for j in range(i + 1, n):
            xj, yj, zj = positions[j]
            dx, dy, dz = xi - xj, yi - yj, zi - zj
            dx -= box * round(dx / box)
            dy -= box * round(dy / box)
            dz -= box * round(dz / box)
            r2 = dx * dx + dy * dy + dz * dz
            if histogram is not None:
                index = int(math.sqrt(r2) / bin_width)
                if index < len(histogram):
                    histogram[index] += 1
            if r2 < cutoff2:
                inv6 = 1.0 / (r2 * r2 * r2)
                potential += 4 * (inv6 * inv6 - inv6) - SHIFT
                scale = 24 * (2 * inv6 * inv6 - inv6) / r2   # F = -dU/dr
                for d, delta in enumerate((dx, dy, dz)):
                    result[i][d] += scale * delta
                    result[j][d] -= scale * delta
    return result, potential


def step(positions, velocities, force, box, dt, histogram=None):
    """One velocity Verlet time step."""
    for r, v, f in zip(positions, velocities, force):
        for d in range(3):
            v[d] += 0.5 * dt * f[d]
            r[d] = (r[d] + dt * v[d]) % box
    force, potential = forces(positions, box, histogram)
    for v, f in zip(velocities, force):
        for d in range(3):
            v[d] += 0.5 * dt * f[d]
    return force, potential


def radial_distribution(histogram, samples, n, box, bin_width=0.05):
    """g(r): how crowded each distance is compared with a random gas."""
    density = n / box ** 3
    curve = []
    for index, count in enumerate(histogram):
        inner, outer = index * bin_width, (index + 1) * bin_width
        shell = 4 / 3 * math.pi * (outer ** 3 - inner ** 3)
        ideal_pairs = 0.5 * n * density * shell
        curve.append((inner + bin_width / 2, count / (samples * ideal_pairs)))
    return curve


def simulate(cells=3, density=0.844, target=0.722, dt=0.004,
             equilibration=800, production=1200, seed=1):
    positions, box = fcc_lattice(cells, density)
    n = len(positions)
    velocities = initial_velocities(n, target, seed)
    force, potential = forces(positions, box)

    # Stage 1: melt the crystal and hold the temperature near the target.
    for number in range(equilibration):
        force, potential = step(positions, velocities, force, box, dt)
        if number % 10 == 0:
            rescale(velocities, target)

    # Stage 2: no more rescaling, so total energy should stay constant.
    histogram = [0] * int(box / 2 / 0.05)
    energies, temperatures, potentials = [], [], []
    for _ in range(production):
        force, potential = step(positions, velocities, force, box, dt, histogram)
        energies.append((potential + kinetic_energy(velocities)) / n)
        temperatures.append(temperature(velocities))
        potentials.append(potential / n)

    mean_energy = sum(energies) / len(energies)
    return {
        "atoms": n,
        "temperature": sum(temperatures) / len(temperatures),
        "potential_per_atom": sum(potentials) / len(potentials),
        "energy_per_atom": mean_energy,
        "energy_fluctuation": max(abs(e - mean_energy) for e in energies),
        "momentum": [sum(v[d] for v in velocities) for d in range(3)],
        "rdf": radial_distribution(histogram, production, n, box),
    }


def save_plot(curve, path):
    """Write g(r) as a small SVG picture that opens in any browser."""
    width, height, margin = 640, 400, 50
    r_max = curve[-1][0]
    g_max = max(g for _, g in curve) * 1.1

    def point(r, g):
        x = margin + r / r_max * (width - 2 * margin)
        y = height - margin - g / g_max * (height - 2 * margin)
        return f"{x:.1f},{y:.1f}"

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
             'font-family="sans-serif" font-size="12" style="background:white">',
             f'<text x="{margin}" y="25" font-size="15">Liquid argon: radial distribution function g(r)</text>',
             f'<path d="M{point(0, g_max)} L{point(0, 0)} L{point(r_max, 0)}" fill="none" stroke="black"/>',
             f'<path d="M{point(0, 1)} L{point(r_max, 1)}" stroke="gray" stroke-dasharray="4"/>',
             f'<polyline fill="none" stroke="#1668c7" stroke-width="2" points="{" ".join(point(r, g) for r, g in curve)}"/>']
    for tick in range(int(r_max) + 1):
        x = point(tick, 0).split(",")[0]
        parts.append(f'<text x="{x}" y="{height - margin + 18}" text-anchor="middle">{tick}</text>')
    for tick in range(int(g_max) + 1):
        y = float(point(0, tick).split(",")[1]) + 4
        parts.append(f'<text x="{margin - 10}" y="{y:.1f}" text-anchor="end">{tick}</text>')
    parts.append(f'<text x="{width / 2}" y="{height - 10}" text-anchor="middle">r / sigma</text></svg>')
    with open(path, "w", encoding="utf-8") as file:
        file.write("\n".join(parts))


def main():
    print("Simulating 108 argon atoms. This takes a little while...")
    result = simulate()
    peak_r, peak_g = max(result["rdf"], key=lambda pair: pair[1])
    print(f"Temperature:           {result['temperature'] * EPSILON_K:.1f} K")
    print(f"Potential energy/atom: {result['potential_per_atom']:.3f} epsilon")
    print(f"Total energy/atom:     {result['energy_per_atom']:.3f} epsilon")
    print(f"Largest energy wobble: {result['energy_fluctuation']:.5f} epsilon")
    print(f"First g(r) peak:       {peak_r * 3.405:.2f} angstrom, height {peak_g:.2f}")
    with open("rdf.csv", "w", encoding="utf-8") as file:
        file.write("r_sigma,g_r\n")
        file.writelines(f"{r:.3f},{g:.4f}\n" for r, g in result["rdf"])
    save_plot(result["rdf"], "rdf.svg")
    print("Saved rdf.csv and rdf.svg")


if __name__ == "__main__":
    main()
