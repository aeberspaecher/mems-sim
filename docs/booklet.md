# One sensor, from idea to yield

*A first read, in a quarter of an hour*

This page follows a single device through the whole package: a capacitive accelerometer, as it sits in airbags and phones.
It starts with a mass on a spring and ends with the number of good chips on a wafer. Every figure comes from one of the notebooks, which hold the code and the details.
You need some school physics, and no experience with MEMS.

To learn the subject properly, with derivations, worked examples and problems, read the book {doc}`book`.

## 1. The idea

A mass hangs on springs inside a chip. When the chip is accelerated, the mass stays behind a little. Measure how far, and you know the acceleration.

Two laws are enough. The spring pulls back with $kx$, and the mass needs the force $ma$ to follow. In balance

$$x = \frac{m}{k}\,a = \frac{a}{\omega_0^2},\qquad \omega_0 = \sqrt{k/m}.$$

The mass and the spring have dropped out. **Only the resonance counts.** A slow sensor moves far and a fast one hardly moves. Nobody can design around this, and it returns in every chapter.

Our sensor resonates at 26.6 kHz. At one g, the acceleration of a falling apple, the mass then moves by 0.35 nm. That is hardly more than the distance of two atoms in a crystal. The whole art of this device is to see such a distance.

The sensor follows the early accelerometers of Analog Devices (US patent 5,345,824 and the ADXL50). Published are its spring constant of about 5.6 N/m, its sense capacitance of about 60 fF, and the number of its fingers. All other
dimensions in this booklet are choices of mems-sim that lead to these numbers.

## 2. Masks, and what they make

A chip is built like a layer cake. A film is deposited, covered with a pattern, and etched. Some films serve only as a filling: once the structure stands on them, acid removes them, and the structure is free.

![The process step by step. The filling (oxide) is removed at the end.](booklet/200_1.png)

The designer draws the patterns. For the accelerometer they look like this: a long plate with 54 fingers stands between fixed fingers, and four folded springs hold it at its ends.

![Masks of the accelerometer, and its upper right corner.](booklet/500_0.png)

![The same corner as a solid, after the release. The height is enlarged three times.](booklet/500_1.png)

Two things deserve a look. The plate is full of holes, because the acid has to get under it. And the springs are folded: the film is under stress after the deposition, and a folded spring can expand freely. A straight beam between two anchors could not, and its
frequency would change from wafer to wafer.

More: notebook [200 (process and cross sections)](notebooks/200_process_and_cross_sections.ipynb), notebook [110 (residual stress and buckling)](notebooks/110_residual_stress_buckling.ipynb).

## 3. How stiff is it?

One beam of a folded spring bends like a letter S, because both ends stay parallel. Beam theory gives $12EI/L^3$ for it. Two beams in series and four springs side by side make

$$k = \frac{24EI}{L^3} = \frac{2Etw^3}{L^3},$$

with the length $L$, the width $w$, the thickness $t$ and Young's modulus $E$. mems-sim has three ways to this number, and it always shows them together: by hand, with a fast model of beams, and with finite elements in three dimensions.

![Three ways to the same numbers.](booklet/500_3.png)

They agree within a few percent along the sensitive direction. Out of the plane they do not: the plate is 450 µm long and only 2 µm thick, so it bends like a sheet of paper. The beam model takes it as rigid, and the finite elements are right.

![The mode that measures, and the lowest mode out of the plane.](booklet/500_2.png)

Look at $w^3$ in the formula. A spring that comes out 5 % too narrow is 14 % too soft. Remember this for chapter 7.

More: notebook [100 (beams and springs)](notebooks/100_beams_and_springs.ipynb).

## 4. From motion to a signal

A moving finger stands between two fixed ones. It is the middle plate of two capacitors. When the mass moves by $x$, one gap $g$ shrinks and the other one grows:

$$C = \frac{\varepsilon A}{g \mp x},\qquad \Delta C \approx 2C_0\,\frac{x}{g}.$$

For one g the difference is 52 aF. That corresponds to some 320 electrons at one volt. It can be measured, because the two capacitors form a bridge and everything that disturbs both of them cancels.

![Both capacitors against the acceleration, and the response against the frequency.](booklet/500_4.png)

A voltage between two plates also pulls them together. This force grows as the gap shrinks, and at some voltage the spring loses: the plates snap together. The voltage for this **pull-in** is 5.4 V for one side of our sensor. With equal voltages on both sides the forces cancel, and 7 V are possible.
The designer uses the same force for a self test: a voltage on a few extra fingers moves the mass as an acceleration would.

![Self test: a voltage imitates an acceleration.](booklet/500_5.png)

More: notebook [300 (parallel plate and pull-in)](notebooks/300_parallel_plate_and_pull_in.ipynb).

## 5. The noise of the air

The sensor is small enough to feel single molecules. The gas between the fingers brakes the mass, and the same collisions shake it. Physics ties both together: the more a sensor is damped, the louder it is. In units of acceleration

$$a_n = \frac{\sqrt{4k_BTb}}{m}\quad\text{per}\quad\sqrt{\text{Hz}}.$$

Our sensor has a mass of 0.2 µg and a noise of 143 µg/√Hz. (The first µg is a mass and the second a millionth of the acceleration of gravity. The field lives with that.)

![Thermal noise against the mass, for different quality factors.](booklet/310_4.png)

A heavier mass is quieter, but it needs area. Less gas is quieter too, but then the sensor rings like a bell. Compared with six measured plates, the damping in mems-sim is 6 to 21 % too low.

More: notebook [310 (damping and thermal noise)](notebooks/310_damping_and_thermal_noise.ipynb).

## 6. The view of the circuit designer

Nobody wants to run finite elements inside a circuit simulator. So the sensor is reduced to a mass, a spring, a damper and a few capacitors that depend on the position. mems-sim writes this as a file for SPICE.

![A shock in the circuit simulator, and the motion of the mass.](booklet/501_1.png)

The lines and bond pads add capacitance that does not move. It does not change the motion, but it thins out the signal:

![What parasitic capacitance does to the signal.](booklet/501_2.png)

More: notebook [501 (accelerometer with readout circuit)](notebooks/501_accelerometer_with_readout_circuit.ipynb), notebook [341 (equivalent circuits in SPICE)](notebooks/341_equivalent_circuits_in_spice.ipynb).

## 7. No two chips are equal

Up to here there was one sensor. A factory makes millions, and each film is a little thicker here and thinner there. Lines come out narrower or wider, and the fingers do not stand exactly in the middle of their gaps.
Which of these errors matters? The table answers for each result. The figures are shares of its variance.

![Influence of each tolerance on each result.](booklet/502_0.png)

The width of the lines rules resonance, noise and pull-in at the same time. Here is the $w^3$ of chapter 3 again. The offset has a cause of its own: a finger that stands 2 nm off the middle looks like an acceleration of 6 g. This also follows from chapter 1, because $a = \omega_0^2x$.

A few dozen runs of the full model are enough to learn how the results depend on the tolerances. A fast substitute then makes whole lots of wafers in a second. We set limits for a good chip and count. These limits are assumptions, and so are most tolerances.

![One wafer, the average of 750 wafers, and the yield of each lot.](booklet/502_2.png)

92 % of the chips are good. The more interesting number is its uncertainty: chips of one lot resemble each other, so 30 lots are little more than 30 independent experiments. With 95 % confidence the true yield lies between 90 and 94 %.

More: notebook [502 (yield of the accelerometer)](notebooks/502_yield_of_the_accelerometer.ipynb), notebook [401 (wafer maps and correlated scatter)](notebooks/401_wafer_maps_correlated_scatter.ipynb).

## 8. Better process or better design?

There are two ways to more good chips. The first is a better process: ask what each tolerance costs.

![Yield if one tolerance is halved.](booklet/502_4.png)

The second costs nothing but thought. Another sensor of the same kind, with gaps of 2 µm that the generic process allows, starts with a yield of 90.7 %. A search changes the length and width of its springs, its plate and its fingers, and asks for each candidate how far its limits
are from the scatter.

![Reserve of each limit before and after the search, and the offset of the chips.](booklet/411_3.png)

The result has 95.4 % on the same area. The search found what chapter 1 suggests: the offset was the problem, and it grows with the square of the resonance. So it made the sensor slower, just so far that the lowest allowed resonance stays safe. Signal and noise, which had no need, even improved.
What remains comes mostly from the offset, and there only better aligned fingers help.

More: notebook [411 (accelerometer for the best yield)](notebooks/411_accelerometer_for_the_best_yield.ipynb), notebook [410 (design against line width)](notebooks/410_design_against_line_width.ipynb).

## 9. When it falls

A phone falls on a stone floor. For a fraction of a millisecond the sensor feels thousands of g, a hundred times more than it was made for. In a slow shock its fingers touch at 3700 g. So it needs stops that touch first.

![A shock of 15 000 g, with and without stops.](booklet/503_1.png)

The springs survive easily: at the stop they feel 51 MPa, and polysilicon breaks at more than a thousand. The danger is another one. Surfaces that touch may stick, and the soft springs must pull them apart. A stop therefore touches with a few square micrometres only.
The same adhesion holds long beams down after the wet etch. For them there is a length beyond which they never come up again:

![Longest beam that frees itself, for three surfaces.](booklet/141_3.png)

More: notebook [503 (shock and stops)](notebooks/503_shock_and_stops.ipynb), notebook [141 (contact and stiction)](notebooks/141_contact_and_stiction.ipynb).

## 10. What the numbers are worth

A simulation is a claim. These are the checks that this sensor has passed, and those that it has not.

| Claim | Checked against | Result |
|---|---|---|
| stiffness | beam theory, finite elements | within a few percent |
| finite elements | a second program (CalculiX) | within 0.5 % |
| spring constant, capacitance | published ADXL50 figures | 5.55 against 5.6 N/m; 60 fF. The dimensions were chosen for this, so it is no prediction |
| damping | six measured plates of others | 6 to 21 % too low |
| circuit | ngspice against the formula | within 0.1 % |
| interval of the yield | 600 simulated productions | holds in 92 to 93 % of the cases, 95 % intended |
| tolerances and limits | nothing | assumptions, until you put in your own |

The last row is the most important one. The package can tell you what follows from a tolerance. It cannot know the tolerances of your factory.

## 11. Your turn

```python
from mems_sim import devices, process

pdk = process.load("surface_poly")
sensor = devices.Accelerometer(gap=2.0, plate=(54, 540))

sensor.layout.write("sensor.gds", pdk.layermap)      # masks
rom = sensor.rom(pdk)                                # mass, spring, damper, capacitors
print(rom.frequency, rom.noise())
```

Change the springs and watch the frequency. Then build a device of your own from named parts, as notebook [010 (build your own device)](notebooks/010_build_your_own_device.ipynb) shows, and follow it through these chapters.

| Chapter | Modules |
|---|---|
| 2 Masks | `layout`, `elements`, `devices`, `process`, `drc`, `masks` |
| 3 Stiffness | `frames`, `fem`, `plates`, `strength` |
| 4 Signal | `electrostatics`, `rom` |
| 5 Noise | `damping` |
| 6 Circuit | `circuit`, `rom` |
| 7 and 8 Yield | `variation`, `surrogate`, `yields`, `study` |
| 9 Shock | `rom`, `nonlinear` |
