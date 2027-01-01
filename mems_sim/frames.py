"""Networks of beams and rigid plates: the fast mechanical model.

Springs are thin beams and proof masses are stiff plates. `Frame` uses just
that: two node beam elements (bending, shear, torsion, stretching, with
exact solutions for end loads) and plates as rigid bodies with their mass
and moments of inertia. A suspension takes milliseconds instead of the
seconds of `fem`, which makes the model fit for design studies and Monte
Carlo; `elements` builds layout and frame from the same centre lines.

Residual stress stretches or compresses the beams after release, taking the
free expansion of the plates into account, and changes their stiffness
through the axial force.

What is left out: the compliance of anchors, plates and the overlap of beams
at corners. Check a final design with `fem`.
"""

import numpy as np
from scipy import linalg, sparse
from scipy.sparse.linalg import splu

from . import materials
from .fem import AXES, Modes
from .layout import boolean
from .units import G


def polygon_moments(polygons):
    """Area, centre and second moments of an area.

    Parameters
    ----------
    polygons : sequence of polygons
        The polygons; overlaps count once.

    Returns
    -------
    area : float
        Area [µm²].
    centre : ndarray, shape (2,)
        Centroid [µm].
    moments : ndarray, shape (3,)
        Integrals of x², y² and xy about the centroid [µm⁴].
    """
    A, S, I = 0.0, np.zeros(2), np.zeros(3)
    for p in boolean(polygons, [], "or"):
        q = np.roll(p, -1, 0)
        c = p[:, 0]*q[:, 1] - q[:, 0]*p[:, 1]
        sign = 1 if c.sum() > 0 else -1
        A += sign*c.sum()/2
        S += sign*((p + q)*c[:, None]).sum(0)/6
        xx = ((p[:, 0]**2 + p[:, 0]*q[:, 0] + q[:, 0]**2)*c).sum()/12
        yy = ((p[:, 1]**2 + p[:, 1]*q[:, 1] + q[:, 1]**2)*c).sum()/12
        xy = ((p[:, 0]*q[:, 1] + 2*p[:, 0]*p[:, 1] + 2*q[:, 0]*q[:, 1] + q[:, 0]*p[:, 1])*c).sum()/24
        I += sign*np.array([xx, yy, xy])
    c = S/A
    return A, c, I - A*np.array([c[0]**2, c[1]**2, c[0]*c[1]])


def torsion_constant(w, t):
    """Torsion constant of a rectangular section.

    Parameters
    ----------
    w, t : float
        Sides [µm].

    Returns
    -------
    J : float
        Torsion constant [µm⁴], from the series of Saint-Venant.
    """
    a, b = max(w, t), min(w, t)
    n = np.arange(1, 20, 2)
    return a*b**3/3*(1 - 192*b/(np.pi**5*a)*(np.tanh(n*np.pi*a/(2*b))/n**5).sum())


def _shear(material, ex):
    """Shear moduli of a beam along ex: in the plane, and in the upright plane."""
    R = np.array([[ex[0], ex[1], 0], [-ex[1], ex[0], 0], [0, 0, 1]])
    S = np.linalg.inv(materials.rotate_stiffness(material.C, R))
    return 1/S[5, 5], 1/S[4, 4]


class Frame:
    """A suspension of beams and rigid plates in one film.

    Parameters
    ----------
    thickness : float
        Film thickness [µm].
    material : str or Material
        Material of the film.
    stress : float
        Biaxial residual stress of the film before release [MPa].
    shear : bool
        Include shear deformation of the beams.
    """

    def __init__(self, thickness, material="polySi", stress=0.0, shear=True):
        self.t, self.material, self.stress, self.shear = thickness, materials.get(material), stress, shear
        self.xy, self._beams, self._plates, self._fixed = [], [], [], set()
        self._coat = {}

    def node(self, x, y):
        """Number of the node at a point, a new one if there is none.

        Parameters
        ----------
        x, y : float
            Position [µm].

        Returns
        -------
        node : int
            Node number.
        """
        for i, p in enumerate(self.xy):
            if abs(p[0] - x) < 1e-4 and abs(p[1] - y) < 1e-4:
                return i
        self.xy.append((float(x), float(y)))
        return len(self.xy) - 1

    def beam(self, points, width, n=4, bending=1.0, mass=1.0):
        """Beams along a polyline.

        Parameters
        ----------
        points : array, shape (k, 2)
            Centre line [µm].
        width : float
            Width in the plane [µm].
        n : int
            Elements per straight piece (matters for the distributed mass
            and for residual stress).
        bending, mass : float
            Factors on the stiffness out of the plane and on the mass, for
            beams that carry further films (see `plates.Laminate`).
        """
        points = np.asarray(points, float)
        for a, b in zip(points[:-1], points[1:]):
            nodes = [self.node(*(a + (b - a)*s)) for s in np.linspace(0, 1, n + 1)]
            self._beams += [(i, j, width) for i, j in zip(nodes[:-1], nodes[1:])]
            if (bending, mass) != (1.0, 1.0):
                self._coat.update({(i, j): (bending, mass) for i, j in zip(nodes[:-1], nodes[1:])})

    def fix(self, x, y):
        """Clamp the node at a point.

        Parameters
        ----------
        x, y : float
            Position [µm].
        """
        self._fixed.add(self.node(x, y))

    def plate(self, polygons, points, extra_mass=0.0):
        """A rigid plate that holds the ends of beams.

        Parameters
        ----------
        polygons : sequence of polygons
            Outline; gives mass and inertia.
        points : array, shape (k, 2)
            Where beams are attached [µm].
        extra_mass : float
            Further mass spread like the plate [kg].
        """
        self._plates.append((list(polygons), [self.node(*p) for p in points], extra_mass))

    # ------------------------------------------------------------ matrices
    def _element(self, i, j, w):
        t, m = self.t, self.material
        a, b = np.array(self.xy[i]), np.array(self.xy[j])
        L = np.linalg.norm(b - a)
        ex = (b - a)/L
        E, Gp, Gv = m.youngs_modulus((*ex, 0)), *_shear(m, ex)
        A, Iz, Iy = w*t, t*w**3/12, w*t**3/12              # z: bending in the plane, y: out of the plane
        # torsion of a section with two shear moduli: that of a stretched section with one
        GJ = torsion_constant(w*np.sqrt(Gv), t*np.sqrt(Gp))/np.sqrt(Gv*Gp)
        stiffer, heavier = self._coat.get((i, j), (1.0, 1.0))
        Iy, GJ = Iy*stiffer, GJ*stiffer
        K, M = np.zeros((12, 12)), np.zeros((12, 12))
        K[np.ix_([0, 6], [0, 6])] = E*A/L*np.array([[1, -1], [-1, 1]])
        K[np.ix_([3, 9], [3, 9])] = GJ/L*np.array([[1, -1], [-1, 1]])
        mass = m.rho*A*L*heavier
        M[np.ix_([0, 6], [0, 6])] = mass/6*np.array([[2, 1], [1, 2]])
        M[np.ix_([3, 9], [3, 9])] = mass/6*(Iy/stiffer + Iz)/A*np.array([[2, 1], [1, 2]])
        Kg = np.zeros((12, 12))
        for I, dof, s, Gs in ((Iz, [1, 5, 7, 11], 1, Gp), (Iy, [2, 4, 8, 10], -1, Gv)):
            phi = 12*E*I/(Gs*A*5/6*L**2) if self.shear else 0.0
            S = np.diag([1, s, 1, s])
            k = np.array([[12, 6*L, -12, 6*L], [6*L, (4 + phi)*L*L, -6*L, (2 - phi)*L*L],
                          [-12, -6*L, 12, -6*L], [6*L, (2 - phi)*L*L, -6*L, (4 + phi)*L*L]])*E*I/(L**3*(1 + phi))
            mm = np.array([[156, 22*L, 54, -13*L], [22*L, 4*L*L, 13*L, -3*L*L],
                           [54, 13*L, 156, -22*L], [-13*L, -3*L*L, -22*L, 4*L*L]])*mass/420
            g = np.array([[36, 3*L, -36, 3*L], [3*L, 4*L*L, -3*L, -L*L],
                          [-36, -3*L, 36, -3*L], [3*L, -L*L, -3*L, 4*L*L]])/(30*L)
            K[np.ix_(dof, dof)], M[np.ix_(dof, dof)], Kg[np.ix_(dof, dof)] = S @ k @ S, S @ mm @ S, S @ g @ S
        R = np.array([[ex[0], ex[1], 0], [-ex[1], ex[0], 0], [0, 0, 1]])
        T = linalg.block_diag(R, R, R, R)
        return T.T @ K @ T, T.T @ M @ T, T.T @ Kg @ T, E*A, T

    @property
    def misfit(self):
        """Strain by which a free piece of the film would expand."""
        return -self.stress/self.material.biaxial_modulus

    def _build(self, prestress=True):
        n = len(self.xy)
        entries, known = [], {}
        for i, j, w in self._beams:
            d = np.r_[6*i:6*i + 6, 6*j:6*j + 6]
            # equal beams have equal matrices, and most designs repeat a spring
            key = (*np.round(np.subtract(self.xy[j], self.xy[i]), 9), w, self._coat.get((i, j)))
            if key not in known:
                known[key] = self._element(i, j, w)
            entries.append((d, *known[key]))
        # node displacement = T q + g: plates are rigid apart from their free expansion
        owner = {}
        for p, (_, nodes, _) in enumerate(self._plates):
            owner.update(dict.fromkeys(nodes, p))
        free = [i for i in range(n) if i not in owner and i not in self._fixed]
        nq = 6*(len(free) + len(self._plates))
        T, g = sparse.lil_matrix((6*n, nq)), np.zeros(6*n)
        for k, i in enumerate(free):
            T[6*i:6*i + 6, 6*k:6*k + 6] = np.eye(6)
        centres, Mq = [], np.zeros((nq, nq)) if nq < 4000 else sparse.lil_matrix((nq, nq))
        for p, (poly, nodes, extra) in enumerate(self._plates):
            A, c, (Ixx, Iyy, Ixy) = polygon_moments(poly)
            centres.append(c)
            q = 6*(len(free) + p)
            for i in nodes:
                x, y = np.array(self.xy[i]) - c
                block = np.eye(6)
                block[:3, 3:] = [[0, 0, -y], [0, 0, x], [y, -x, 0]]
                T[6*i:6*i + 6, q:q + 6] = block
                g[6*i:6*i + 2] = self.misfit*np.array([x, y])
            r = self.material.rho*self.t + extra/A
            Mp = np.zeros((6, 6))
            Mp[:3, :3] = np.eye(3)*r*A
            h = r*A*self.t**2/12
            Mp[3:, 3:] = [[r*Iyy + h, -r*Ixy, 0], [-r*Ixy, r*Ixx + h, 0], [0, 0, r*(Ixx + Iyy)]]
            Mq[q:q + 6, q:q + 6] = Mp
        T = T.tocsr()
        I = np.concatenate([np.repeat(e[0], 12) for e in entries])
        Jc = np.concatenate([np.tile(e[0], 12) for e in entries])

        def assemble(k, scale=None):
            v = np.concatenate([(e[k] if scale is None else e[k]*scale[m]).ravel() for m, e in enumerate(entries)])
            return sparse.csc_matrix((v, (I, Jc)), (6*n, 6*n))

        K, M = assemble(1), assemble(2)
        f0 = np.zeros(6*n)
        if self.stress and prestress:
            for (d, _, _, _, EA, Te) in entries:
                local = np.zeros(12)
                local[[0, 6]] = np.array([-1, 1])*EA*self.misfit
                f0[d] += Te.T @ local
        Kq = (T.T @ K @ T).tocsc()
        state = None
        if self.stress and prestress:
            q0 = splu(Kq).solve(T.T @ (f0 - K @ g))
            u0 = T @ q0 + g
            N = []
            for (d, _, _, _, EA, Te), (i, j, _) in zip(entries, self._beams):
                ul = Te @ u0[d]
                L = np.linalg.norm(np.subtract(self.xy[j], self.xy[i]))
                N.append(EA*((ul[6] - ul[0])/L - self.misfit))
            Kq = Kq + (T.T @ assemble(3, N) @ T).tocsc()
            state = u0, np.array(N)
        self._parts = M, Mq
        return Kq, sparse.csc_matrix(T.T @ M @ T + Mq), T, state

    # ------------------------------------------------------------ solutions
    def axial_forces(self):
        """Axial forces of the beams after release.

        Returns
        -------
        N : ndarray
            Force per beam element [µN], tension positive.
        """
        state = self._build()[3]
        return np.zeros(len(self._beams)) if state is None else state[1]

    def modes(self, n=6, prestress=True):
        """Eigenmodes.

        Parameters
        ----------
        n : int
            Number of modes.
        prestress : bool
            Include the residual stress.

        Returns
        -------
        modes : fem.Modes
            `shape` holds the displacement of the nodes `xy`.
        """
        K, M, T, _ = self._build(prestress)
        K, M = K.toarray(), M.toarray()
        n = min(n, len(K))
        # the largest 1/λ are the lowest modes, and M need not be well conditioned
        lam, V = linalg.eigh((K + K.T)/2, (M + M.T)/2, subset_by_index=[0, n - 1])
        R = np.zeros((6*len(self.xy), 3))
        R[0::6, 0] = R[1::6, 1] = R[2::6, 2] = 1
        Rq = self._rigid(T.shape[1])
        part = V.T @ (M @ Rq)
        sign = np.where(np.take_along_axis(part, np.abs(part).argmax(1)[:, None], 1)[:, 0] < 0, -1, 1)
        U = (T @ V).T.reshape(n, -1, 6)[:, :, :3]*sign[:, None, None]
        return Modes(np.sign(lam)*np.sqrt(np.abs(lam))/(2*np.pi), U, part*sign[:, None], float((Rq.T @ M @ Rq)[0, 0]))

    def system(self, prestress=True):
        """Matrices for an analysis of one's own, e.g. in `gyro`.

        Parameters
        ----------
        prestress : bool
            Include the residual stress.

        Returns
        -------
        system : gyro.System
            Stiffness, mass, Coriolis matrix, and the displacement of the
            nodes from the unknowns.
        """
        from .gyro import System
        K, M, T, _ = self._build(prestress)
        full, plates = self._parts
        turn = sparse.csc_matrix(([-1.0, 1.0], ([0, 1], [1, 0])), (6, 6))           # z × displacement
        C = T.T @ full @ sparse.kron(sparse.identity(len(self.xy)), turn) @ T
        C = C + sparse.csc_matrix(plates) @ sparse.kron(sparse.identity(T.shape[1]//6), turn)
        keep = np.nonzero(np.arange(T.shape[0]) % 6 < 3)[0]
        return System(K, M, sparse.csc_matrix(C), T[keep], M @ self._rigid(T.shape[1]))

    def _rigid(self, nq):
        """Unit translations in the reduced coordinates."""
        Rq = np.zeros((nq, 3))
        for a in range(3):
            Rq[a::6, a] = 1
        return Rq

    def static(self, acceleration=(0, 0, 0), prestress=True, forces=None, rotations=False):
        """Deflection under a uniform inertial load and forces at nodes.

        Parameters
        ----------
        acceleration : sequence of 3 floats
            Load in units of g.
        prestress : bool
            Include the stiffness change by residual stress.
        forces : dict of (float, float) to sequence of 6 floats, optional
            Forces along x, y, z [µN] and moments about them [µN µm] at
            nodes.
        rotations : bool
            Return the rotations as well.

        Returns
        -------
        u : ndarray, shape (n, 3) or (n, 6)
            Displacement of the nodes [µm], and their rotations [rad].
        """
        K, M, T, _ = self._build(prestress)
        f = np.zeros((len(self.xy), 6))
        for p, q in (forces or {}).items():
            f[self.node(*p)] += q
        f = T.T @ f.ravel() + M @ (self._rigid(T.shape[1]) @ np.asarray(acceleration, float))*G
        u = (T @ splu(K.tocsc()).solve(f)).reshape(-1, 6)
        return u if rotations else u[:, :3]

    def stiffness(self, axis=None, point=None, prestress=True):
        """Stiffness of a plate or a point.

        Parameters
        ----------
        axis : {"x", "y", "z"}, optional
            Direction; without it the whole matrix is returned.
        point : (float, float), optional
            Node on which the force acts, by default the centre of the first
            plate.
        prestress : bool
            Include the stiffness change by residual stress.

        Returns
        -------
        k : float or ndarray, shape (6, 6)
            Force per displacement with all other directions free [N/m], or
            the stiffness matrix for x, y, z and the three rotations.
        """
        K, _, T, _ = self._build(prestress)
        if point is None:
            if not self._plates:
                raise ValueError("no plate: give a point")
            B = np.zeros((T.shape[1], 6))
            q = T.shape[1] - 6*len(self._plates)
            B[q:q + 6] = np.eye(6)
        else:
            i = self.node(*point)
            B = T[6*i:6*i + 6].toarray().T
        F = B.T @ splu(K.tocsc()).solve(B)
        return np.linalg.inv(F) if axis is None else 1/F[AXES[axis], AXES[axis]]

    def spread(self, axis="x"):
        """Ratio of the out-of-axis stiffnesses to that along an axis.

        Parameters
        ----------
        axis : {"x", "y"}
            Working direction.

        Returns
        -------
        ratio : dict of str to float
            Stiffness ratios of the two other directions.
        """
        k = {a: self.stiffness(a) for a in "xyz"}
        return {a: k[a]/k[axis] for a in "xyz" if a != axis}
