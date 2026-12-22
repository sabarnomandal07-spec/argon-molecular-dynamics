# Molecular dynamics of liquid argon

A small simulation of 108 argon atoms with the Lennard-Jones potential, written in plain Python.

Built with help from Claude. I am studying and extending it.

## Run

```
py argon.py
py -m unittest
```

`argon.py` prints the results and saves `rdf.csv` and `rdf.svg`.

## The physics

- Potential: U(r) = 4ε[(σ/r)¹² − (σ/r)⁶], with σ = 3.405 Å and ε/kB = 119.8 K.
- Cut off at 2.5σ and shifted so the energy is zero there.
- Periodic boundaries with the minimum image convention.
- Velocity Verlet integrator, time step 0.004 (about 8.6 fs).
- Reduced density 0.844 and reduced temperature 0.722 (liquid argon, about 86 K).
- First the velocities are rescaled to hold the temperature, then the run continues at constant energy.

## Checks

- The force matches the slope of the energy.
- Total momentum stays zero.
- Total energy stays nearly constant after equilibration.
- g(r) shows the short-range order of a liquid.

## Limits

- 108 atoms and a short run, so averages are rough.
- A simple cutoff with no long-range correction.
- Pair forces are calculated one by one, so large systems are slow.

## Next steps

- Compare g(r) with a published curve for liquid argon and cite it.
- Run several temperatures and see the structure change.
- Compute the diffusion coefficient from the mean squared displacement.
