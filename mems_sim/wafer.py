"""Film stress and wafer bow.

A film under stress bends the wafer it lies on. The bow tells the stress
(that is how it is measured), and too much of it stops the lithography.

- `thermal_stress()`: what cooling down from the deposition leaves behind,
- `stoney()` and `film_stress()`: from the stress to the curvature and back,
- `Wafer`: a wafer with films on both faces, of any thickness,
- `flow()`: the bow after every step of a `process.Process`,
- `shifted()`: the process at another temperature, or on a chip that its
  package stretches. Every device of `devices` and `recipe` takes it::

    w = Wafer(675, 150e3, front=[("Si3N4", 0.3, 1000)])
    w.bow()                                   # µm
    w.bow(temperature=-100)

The stress of a film is the one it has on a flat and rigid wafer, tension
positive. The bow is the height of the rim above the centre: a film under
tension on the front turns the wafer into a bowl, and the bow is positive.

Films are uniform in the plane. A pattern counts with its covered area, so
long lines, which bend a wafer less across than along, are not resolved. The
weight of the wafer and its bow before the first film are left out.
"""

from dataclasses import dataclass, field, replace

import numpy as np
from scipy.optimize import minimize

from . import materials
from .layout import area
from .plates import Laminate
from .process import Deposit


def thermal_stress(film, temperature, substrate="Si"):
    """Stress of a film that expands differently from its wafer.

    Parameters
    ----------
    film, substrate : str or Material
        Film and wafer.
    temperature : float or ndarray
        Change of the temperature since the film was free of this stress,
        negative for cooling [K].

    Returns
    -------
    stress : float or ndarray
        Biaxial stress [MPa], without the stress from the growth of the
        film and without plastic flow.
    """
    f, s = materials.get(film), materials.get(substrate)
    return f.biaxial_modulus*(s.cte - f.cte)*temperature


def stoney(force, thickness, material="Si"):
    """Curvature of a wafer under a thin film, by Stoney's formula.

    Parameters
    ----------
    force : float
        Stress times thickness of the film [N/m = MPa µm].
    thickness : float
        Thickness of the wafer [µm].
    material : str or Material
        The wafer.

    Returns
    -------
    curvature : float
        Curvature [1/µm], positive for a bowl.
    """
    return 6*force/(materials.get(material).biaxial_modulus*thickness**2)


def film_stress(bow, film, thickness, diameter, material="Si"):
    """Film stress from a measured change of the bow.

    Parameters
    ----------
    bow : float
        Bow after minus bow before the deposition [µm], positive when the
        wafer turned into a bowl.
    film : float
        Thickness of the film [µm].
    thickness : float
        Thickness of the wafer [µm].
    diameter : float
        Length over which the bow was measured [µm].
    material : str or Material
        The wafer.

    Returns
    -------
    stress : float
        Stress of the film [MPa].
    """
    return 8*bow/diameter**2/stoney(film, thickness, material)


@dataclass
class Wafer:
    """A round wafer with films.

    Parameters
    ----------
    thickness, diameter : float
        Size of the wafer [µm].
    front, back : sequence of tuple
        Films on the two faces, from the wafer outwards: material, thickness
        [µm], stress [MPa] and, if wanted, the covered share of the area.
    material : str or Material
        The wafer.
    """

    thickness: float = 675.0
    diameter: float = 150e3
    front: list = field(default_factory=list)
    back: list = field(default_factory=list)
    material: str = "Si"

    @property
    def laminate(self):
        """The stack as a `plates.Laminate`, z = 0 in the middle of the wafer."""
        layers = [_layer(*q) for q in reversed(self.back)] + [(self.material, self.thickness)]
        below = sum(q[1] for q in self.back)
        return Laminate(layers + [_layer(*q) for q in self.front], offset=-self.thickness/2 - below)

    def curvature(self, temperature=0.0):
        """Curvature, as long as the bow is small.

        Parameters
        ----------
        temperature : float
            Change of the temperature since the given stresses were valid [K].

        Returns
        -------
        curvature : float
            Curvature [1/µm], positive for a bowl.
        """
        return float(-self.laminate.free_state(temperature)[1][0])

    def bow(self, temperature=0.0, large=False):
        """Height of the rim above the centre.

        Parameters
        ----------
        temperature : float
            Change of the temperature [K].
        large : bool
            Include that a wafer that bends by more than its thickness also
            stretches and gets stiffer, see `shape()`. The bow is then the
            larger one of the two directions.

        Returns
        -------
        bow : float
            Bow [µm].
        """
        k = self.curvature(temperature)
        if large:
            a, b = self.shape(temperature)
            k = a if abs(a) >= abs(b) else b
        return k*self.diameter**2/8

    def shape(self, temperature=0.0):
        """Principal curvatures with large deflection.

        A bowl cannot be made from a flat plate without stretching it. So the
        curvature stays behind Stoney's formula, and beyond a critical one
        the wafer gives up the bowl and rolls up around one axis. The model
        is the one of Freund (J. Mech. Phys. Solids 48, 1159 (2000)): the
        curvature is the same everywhere. `plates.Plate.large()` knows the
        true shape.

        Parameters
        ----------
        temperature : float
            Change of the temperature [K].

        Returns
        -------
        curvatures : ndarray, shape (2,)
            The larger one first [1/µm]. The axes of a silicon wafer are
            taken into account.
        """
        lam, R = self.laminate, self.diameter/2
        k0 = lam.free_state(temperature)[1]
        S = np.linalg.inv(lam.A)
        # a disc whose middle plane has the Gaussian curvature G stores c G²/2 per area
        c = R**4/24/(3*S[0, 0] + 3*S[1, 1] + 2*S[0, 1] + S[2, 2])
        unit = lam.thickness/R**2
        D, c, k0 = lam.bending/lam.bending[0, 0], c*unit**2/lam.bending[0, 0], k0/unit

        def energy(k):
            d, G = k - k0, k[0]*k[1] - k[2]**2/4
            slope = D @ d + c*G*np.array([k[1], k[0], -k[2]/2])
            return d @ D @ d/2 + c*G**2/2, slope
        size = np.abs(k0).max()
        best = None
        # a bowl, and rolled up along the axes of the crystal or between them
        for start in ((1, 1, 0), (1, .1, 0), (1, .9, 1)):
            x0 = np.sign(k0[0])*min(size, 1 + size**(1/3))*np.array(start, float)
            r = minimize(energy, x0, jac=True, method="BFGS", options={"gtol": 1e-9*(1 + size)})
            if best is None or r.fun < best.fun - 1e-9*(1 + abs(best.fun)):
                best = r
        k = -best.x*unit
        e = np.linalg.eigvalsh([[k[0], k[2]/2], [k[2]/2, k[1]]])
        return e[np.argsort(-np.abs(e))]

    def critical(self):
        """Curvature at which the bowl rolls up.

        Returns
        -------
        curvature : float
            Largest possible curvature of a bowl [1/µm]. For an isotropic
            wafer it is 4 h/(R² √(1 + ν)).
        """
        lam, R = self.laminate, self.diameter/2
        S, D = np.linalg.inv(lam.A), lam.bending
        c = R**4/24/(3*S[0, 0] + 3*S[1, 1] + 2*S[0, 1] + S[2, 2])
        return float(np.sqrt(min((D[0, 0] + D[1, 1])/2 - D[0, 1], 2*D[2, 2])/c))

    def stress(self, temperature=0.0):
        """Mean stress of the films after the wafer has bent.

        Parameters
        ----------
        temperature : float
            Change of the temperature [K].

        Returns
        -------
        stress : dict
            ``"front"`` and ``"back"`` with one value per film, and
            ``"wafer"`` with the stress at its lower and upper face [MPa].
        """
        lam = self.laminate
        s = lam.layer_stress(*lam.free_state(temperature), temperature)[:, :, 0]
        n = len(self.back)
        cover = [q[3] if len(q) > 3 else 1.0 for q in [*reversed(self.back), ("", 0, 0), *self.front]]
        mean = s.mean(1)/cover
        return {"back": mean[:n][::-1], "wafer": s[n], "front": mean[n + 1:]}


def _layer(material, thickness, stress=0.0, cover=1.0):
    return materials.get(material).scaled(cover), thickness, stress*cover


@dataclass
class Stage:
    """The wafer after a step of the process.

    Parameters
    ----------
    name : str
        What was done.
    curvature : float
        Curvature [1/µm], positive for a bowl.
    bow : float
        Height of the rim above the centre [µm].
    cover : dict of str to float
        Share of the nominal volume that is left of every film.
    """

    name: str
    curvature: float
    bow: float
    cover: dict


def flow(process, layout=None, diameter=150e3, thickness=None, both=(), margin=10.0, temperature=0.0):
    """Bow of the wafer after every step of a process.

    Parameters
    ----------
    process : Process
        The process. Each film is deposited with its stress on the wafer as
        it is then.
    layout : Layout, optional
        The chip, repeated over the whole wafer. Without it no film is
        etched away, which is the worst case for films of one sign.
    diameter : float
        Diameter of the wafer [µm].
    thickness : float, optional
        Another thickness of the wafer, or of the film ``"handle"`` [µm].
    both : sequence of str
        Films that grow on both faces, as in a furnace. The steps of the
        process leave the back alone.
    margin : float
        Wafer area around the layout [µm].
    temperature : float
        Temperature against the one for which the stresses are given [K].

    Returns
    -------
    stages : list of Stage
        One per step that changes the stack, from the first film on that
        makes the wafer.
    """
    if thickness is not None:
        process = replace(process, wafer=thickness) if process.wafer else process.changed(film="handle", thickness=thickness)
    steps = {s.film: s for s in process.steps if isinstance(s, Deposit)}
    unknown = set(both) - set(steps)
    if unknown:
        raise ValueError(f"{process.name} has no film {', '.join(sorted(unknown))}")
    held = {"substrate": np.zeros(2)}              # stress along x and y if the wafer were flat and not stretched
    back, out = [], []
    strain, kappa = np.zeros(3), np.zeros(3)
    z0 = process.wafer

    def heights(film):
        """Middle of a film on the front; the films below count in full."""
        z = 0.0
        for f, s in steps.items():
            if f == film:
                return z + s.thickness/2
            z += s.thickness
        return -z0/2
    for i, step in enumerate(process.steps, 1):
        if layout is None:
            if not isinstance(step, Deposit):
                continue
            cover = {s.film: 1.0 for s in process.steps[:i] if isinstance(s, Deposit)}
        else:
            regions = process.stacks(layout, margin, upto=i)
            whole = sum(area(p) for p, _ in regions)
            cover = {}
            for p, stack in regions:
                for f, a, b in stack:
                    cover[f] = cover.get(f, 0) + area(p)*(b - a)/whole
            cover = {f: v/steps[f].thickness for f, v in cover.items() if f != "substrate"}
        if isinstance(step, Deposit):
            m = materials.get(step.material)
            q = Laminate([(m, 1.0)]).Q[0]
            # the film is laid on the wafer as it is now: stretched and bent
            held[step.film] = step.stress - (q @ (strain + heights(step.film)*kappa))[:2] if i > 1 else \
                np.full(2, float(step.stress))
            if step.film in both:
                low = -z0 - sum(steps[f].thickness for f in back) - step.thickness/2
                held["back of " + step.film] = step.stress - (q @ (strain + low*kappa))[:2]
                back.append(step.film)
        layers = [_layer(steps[f].material, steps[f].thickness, held["back of " + f].mean()) for f in reversed(back)]
        if z0:
            layers.append((process.substrate, z0))
        layers += [_layer(s.material, s.thickness, held[f].mean(), cover[f]) for f, s in steps.items()
                   if cover.get(f, 0) > 1e-9]
        present = [f for f in steps if cover.get(f, 0) > 1e-9]
        # films that are gone leave no gap worth counting in a stack of hundreds of micrometres
        lam = Laminate(layers, offset=-z0 - sum(steps[f].thickness for f in back))
        strain, kappa = lam.free_state()
        if temperature:
            k = float(-lam.free_state(temperature)[1][0])
        else:
            k = float(-kappa[0])
        if lam.thickness < 50:
            continue
        kind = type(step).__name__.lower()
        name = f"{kind} {step.film}" if not kind == "etch" else f"etch {' and '.join(step.films)}"
        out.append(Stage(name, k, k*diameter**2/8, {f: cover[f] for f in present}))
    return out


def shifted(process, temperature=0.0, strain=0.0, substrate=None):
    """The process at another temperature, or on a stretched chip.

    Parameters
    ----------
    process : Process
        The process; the stresses of its films hold at room temperature.
    temperature : float
        Change of the temperature [K].
    strain : float
        Strain of the chip surface, the same along x and y, beyond its own
        thermal expansion, e.g. from `package.Package.strain()`.
    substrate : str or Material, optional
        What the structure is anchored to, by default the wafer.

    Returns
    -------
    process : Process
        With other film stresses. The stiffness of the films stays as it is,
        although polysilicon and silicon get softer with temperature.
    """
    base = materials.get(substrate or process.substrate)

    def move(s):
        if not isinstance(s, Deposit):
            return s
        m = materials.get(s.material)
        return replace(s, stress=s.stress + float(thermal_stress(m, temperature, base)) + m.biaxial_modulus*strain)
    return replace(process, steps=[move(s) for s in process.steps])
