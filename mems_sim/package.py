"""Package stress: a chip glued to something that expands differently.

The glue hardens hot. On the way down to room temperature the carrier
shrinks more than the silicon, compresses the chip and bends it. The devices
on the chip feel this as a strain of their anchors, and it changes with every
change of the temperature.

`Package` has three models of the same stack::

    p = Package(("Si", 400), ("epoxy", 30), ("alumina", 1000), size=3000, stress_free=120)
    p.strain(25)                       # strain of the chip surface in its middle
    p.surface_stress(25)([[1000, 0]])  # stress anywhere on the surface [MPa]
    model = p.fem()                    # three dimensions, a quarter of it

- laminate theory for the middle of a large chip, for any number of layers,
- shear lag: near the edges, and everywhere on soft glue, the chip does not
  follow the carrier. The glue works as a shear spring. Chip, pedestal and
  carrier must be thin compared with the size of the chip,
- finite elements, for everything else: a chip with a cavity, a thick
  pedestal, a carrier that is larger than the chip, the stress within one
  chip thickness of the edge.

What a device makes of it: `wafer.shifted()` turns the strain into film
stress for every device of the library, `piezoresistive` takes
`surface_stress()`, and `displacement()` tells how far two anchors move
against each other.

Everything is elastic, and each material has one expansion at all
temperatures. Glue creeps, and above its glass transition it is soft: take
the glass transition as the stress-free temperature if it is lower than the
temperature of curing.
"""

from dataclasses import dataclass, field, replace

import numpy as np

from . import materials
from .fem import ElasticModel
from .geometry import Body, Solid
from .layout import boolean, rect
from .mesh import Mesh
from .piezoresistive import surface_stress
from .plates import Laminate


@dataclass
class Package:
    """A chip on glue on a carrier.

    Parameters
    ----------
    chip, glue, carrier : (str or Material, float)
        Material and thickness [µm].
    size : float or (float, float)
        Size of the chip [µm].
    stress_free : float
        Temperature at which the glue became hard [°C].
    below : sequence of tuple
        Further layers below the carrier, from the top down, in the same
        form. They count as bonded at the same temperature.
    pedestal : tuple, optional
        A block between chip and glue as large as the chip, e.g. glass:
        material and thickness [µm].
    carrier_size : float or (float, float), optional
        Size of the carrier and what is below, by default that of the chip.
        Only `fem()` uses it.
    """

    chip: tuple = ("Si", 400.0)
    glue: tuple = ("epoxy", 30.0)
    carrier: tuple = ("alumina", 1000.0)
    size: float | tuple = 3000.0
    stress_free: float = 120.0
    below: list = field(default_factory=list)
    pedestal: tuple | None = None
    carrier_size: float | tuple | None = None

    def __post_init__(self):
        self.size = tuple(np.broadcast_to(np.asarray(self.size, float), 2).tolist())
        big = self.size if self.carrier_size is None else self.carrier_size
        self.carrier_size = tuple(np.broadcast_to(np.asarray(big, float), 2).tolist())
        if min(np.subtract(self.carrier_size, self.size)) < 0:
            raise ValueError("the carrier is smaller than the chip")

    # ------------------------------------------------------------ plates
    @property
    def laminate(self):
        """The stack as a `plates.Laminate`, z = 0 at its bottom."""
        return Laminate([*reversed(self.below), self.carrier, self.glue, *self._upper])

    @property
    def _upper(self):
        return [q for q in (self.pedestal, self.chip) if q is not None]

    def _middle(self, temperature):
        lam, dT = self.laminate, temperature - self.stress_free
        strain, kappa = lam.free_state(dT)
        return lam, strain, kappa, lam.layer_stress(strain, kappa, dT)[-1]

    @property
    def transfer_length(self):
        """Distance from the edge over which the chip takes up the load [µm].

        A chip that is not much larger than this hardly follows the carrier.
        """
        m0, h0 = materials.get(self.glue[0]), self.glue[1]
        low, up = Laminate([*reversed(self.below), self.carrier]), Laminate(self._upper)
        both = np.array([1, 1, 0])
        # per equal strain or curvature in both directions
        A1, A2 = (q.A[0] @ both for q in (up, low))
        D = sum(q.bending[0] @ both for q in (up, low))
        z1, z2 = up.B[0] @ both/A1, low.B[0] @ both/A2           # neutral planes
        d = z1 + h0 + low.thickness - z2
        # a third of the shear of the parts next to the glue
        give = h0/m0.C[4, 4] + sum(t/(3*materials.get(m).C[4, 4]) for m, t in self._upper + [self.carrier, *self.below])
        return float(np.sqrt(give/(1/A1 + 1/A2 + d**2/D)))

    def share(self, x, axis=0):
        """Share of the stress of a very large chip that is reached at a place.

        Parameters
        ----------
        x : float or ndarray
            Distance from the middle of the chip [µm].
        axis : {0, 1}
            Along x or y.

        Returns
        -------
        share : float or ndarray
            1 − cosh(x/l)/cosh(a/l) with half the size a and the
            `transfer_length` l; zero outside the chip.
        """
        a, x = self.size[axis]/2, np.abs(np.asarray(x, float))
        k = 1/self.transfer_length
        # written with decaying exponentials, for large chips
        y = 1 - np.exp(k*(np.minimum(x, a) - a))*(1 + np.exp(-2*k*np.minimum(x, a)))/(1 + np.exp(-2*k*a))
        return np.where(x <= a, y, 0.0)[()]

    def curvature(self, temperature, lag=True):
        """Curvature of the chip in its middle.

        Parameters
        ----------
        temperature : float
            Temperature [°C].
        lag : bool
            Include that the glue gives way.

        Returns
        -------
        curvature : float
            Curvature [1/µm], positive when the chip is a bowl. A carrier
            that shrinks more makes it a dome.
        """
        k = -self._middle(temperature)[2][0]
        return float(k*(self.share(0) if lag else 1))

    def warpage(self, temperature, length=None, lag=True):
        """Height of the middle of the chip above its edge.

        Parameters
        ----------
        temperature : float
            Temperature [°C].
        length : float, optional
            Length of the profile, by default the size along x [µm].
        lag : bool
            Include that the glue gives way.

        Returns
        -------
        warpage : float
            Height [µm], positive for a dome.
        """
        L = self.size[0] if length is None else length
        x = np.linspace(0, L/2, 401)
        k = -self._middle(temperature)[2][0]*(self.share(x) if lag else np.ones_like(x))
        slope = np.r_[0, np.cumsum((k[1:] + k[:-1])/2*np.diff(x))]
        return float(-np.sum((slope[1:] + slope[:-1])/2*np.diff(x)))

    def surface_stress(self, temperature, lag=True):
        """Stress at the upper surface of the chip, as a function.

        Parameters
        ----------
        temperature : float
            Temperature [°C].
        lag : bool
            Include that the glue gives way.

        Returns
        -------
        stress : callable
            ``stress(xy)`` returns xx, yy, xy [MPa], as
            `piezoresistive.Resistor.change()` wants it. Each component
            fades only towards its own edges.
        """
        top = self._middle(temperature)[3][1]

        def stress(xy):
            xy = np.atleast_2d(np.asarray(xy, float))
            f = np.stack([self.share(xy[:, a], a) if lag else np.ones(len(xy)) for a in (0, 1)], 1)
            return np.c_[top[0]*f[:, 0], top[1]*f[:, 1], np.zeros(len(xy))]
        return stress

    def strain(self, temperature, xy=(0.0, 0.0), lag=True):
        """Strain of the chip surface beyond its own thermal expansion.

        Parameters
        ----------
        temperature : float
            Temperature [°C].
        xy : (float, float)
            Place [µm].
        lag : bool
            Include that the glue gives way.

        Returns
        -------
        strain : float
            Mean of both directions, for `wafer.shifted()`.
        """
        return float(self._strain(self.surface_stress(temperature, lag)(xy))[0, :2].mean())

    def _strain(self, stress):
        return np.linalg.solve(Laminate([(self.chip[0], 1.0)]).Q[0], np.asarray(stress).T).T

    def displacement(self, x, temperature, axis=0, lag=True):
        """Motion of a point of the surface along an axis through the middle.

        Parameters
        ----------
        x : float or ndarray
            Position on the axis [µm].
        temperature : float
            Temperature [°C].
        axis : {0, 1}
            Along x or y.
        lag : bool
            Include that the glue gives way.

        Returns
        -------
        u : float or ndarray
            Displacement against the middle of the chip [µm], without the
            thermal expansion of the chip itself: a structure of the same
            material does not notice that.
        """
        a = self.size[axis]/2
        s = np.linspace(-a, a, 2001)
        at = np.zeros((len(s), 2))
        at[:, axis] = s
        e = self._strain(self.surface_stress(temperature, lag)(at))[:, axis]
        u = np.r_[0, np.cumsum((e[1:] + e[:-1])/2*np.diff(s))]
        return np.interp(x, s, u - u[len(s)//2])

    # ------------------------------------------------------------ finite elements
    def solid(self, chip=None):
        """A quarter of the package in three dimensions.

        Parameters
        ----------
        chip : geometry.Solid, optional
            Another chip, e.g. one with a cavity from `Process.build()`. It
            is moved onto the glue, and only its quarter x > 0, y > 0 is
            used.

        Returns
        -------
        solid : geometry.Solid
            With the films ``"chip"``, or those of the given chip,
            ``"pedestal"``, ``"glue"``, ``"carrier"`` and ``"below 1"`` and so on. The
            bottom is at z = 0.
        """
        (X, Y), (x, y) = self.carrier_size, self.size
        wide, small = [rect(X/4, Y/4, X/2, Y/2)], [rect(x/4, y/4, x/2, y/2)]
        names = [f"below {i}" for i in range(len(self.below), 0, -1)] + ["carrier", "glue", "pedestal"]
        bodies, z = [], 0.0
        for name, (m, t) in zip(names, [*reversed(self.below), self.carrier, self.glue, *self._upper[:-1]]):
            bodies.append(Body(small if name in ("glue", "pedestal") else wide, z, z + t, materials.get(m), name))
            z += t
        if chip is None:
            m, t = self.chip
            return Solid(bodies + [Body(small, z, z + t, materials.get(m), "chip")])
        low = min(b.z0 for b in chip.bodies)
        up = z - low
        for b in chip.bodies:
            part = boolean(b.polygons, small, "and")
            if part:
                bodies.append(replace(b, polygons=part, z0=b.z0 + up, z1=b.z1 + up,
                                      z_mid=None if b.z_mid is None else b.z_mid + up))
        return Solid(bodies)

    def fem(self, h=None, hz=None, chip=None):
        """Finite elements for a quarter of the package, free to bend.

        Its point x = y = z = 0 stays where it is. Use it with the change of
        the temperature since the glue became hard::

            dT = 25 - p.stress_free
            u = model.static(temperature=dT)
            s = piezoresistive.surface_stress(model, u, temperature=dT)

        Parameters
        ----------
        h : float or callable, optional
            Largest element in the plane [µm], by default a sixteenth of the
            chip.
        hz : float, optional
            Largest element along z [µm], by default one per layer.
        chip : geometry.Solid, optional
            Another chip, see `solid()`.

        Returns
        -------
        model : fem.ElasticModel
            The model. Its mesh ends at the planes of symmetry.
        """
        mesh = Mesh.from_solid(self.solid(chip), h=h or max(self.size)/16, hz=hz)
        origin = np.nonzero(np.abs(mesh.points).max(1) < 1e-6)[0]
        return ElasticModel(mesh, fixed=origin, mirror={"x": 0.0, "y": 0.0})

    def solve(self, temperature, **options):
        """Deformation and stress from finite elements.

        Parameters
        ----------
        temperature : float
            Temperature [°C].
        **options
            Arguments of `fem()`.

        Returns
        -------
        model : fem.ElasticModel
            The quarter.
        u : ndarray, shape (N, 3)
            Displacement of its nodes [µm].
        stress : callable
            Stress at the top of the whole chip, ``stress(xy)``, like
            `surface_stress()`.
        """
        model, dT = self.fem(**options), temperature - self.stress_free
        u = model.static(temperature=dT)
        quarter = surface_stress(model, u, temperature=dT)

        def stress(xy):
            xy = np.atleast_2d(np.asarray(xy, float))
            s = quarter(np.abs(xy))
            s[:, 2] *= np.sign(xy[:, 0]*xy[:, 1])
            return s
        return model, u, stress
