# Conventions

- **Units**: µm, µN, MPa, kg, s, V, pF, pC. They fit together without
  factors: 1 µN/µm = 1 N/m, 1 µN/µm² = 1 MPa. Densities are in kg/µm³, see
  `mems_sim.units`.
- **Axes**: x and y lie in the wafer, z points up. z = 0 is the upper surface
  of the wafer, or the lower surface of the handle wafer for SOI. For single
  crystal silicon x runs along ⟨110⟩, the wafer flat.
- **Film stress** is the biaxial stress in the film before release, tension
  positive. A released narrow beam between fixed ends keeps (1 − ν) of it.
- **Stress vectors** are ordered xx, yy, zz, yz, xz, xy.
- **Tolerances** are 3σ of normal and independent distributions.
- **Line width loss** is the total change of the width, half of it on each
  side.
- **Acceleration** is the inertial acceleration on the mass: positive values
  push it towards positive axes.
- **Voltages** refer to the moving mass. Forces pull towards the electrode
  whatever the sign.
- **Frequencies** are in Hz. A negative frequency stands for an unstable mode:
  the structure has buckled.
- **Time dependence** of responses is exp(+iωt).
