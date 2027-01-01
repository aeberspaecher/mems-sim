"""Structural mechanics with finite elements: deflection, stress, modes.

`ElasticModel` puts quadratic elements (27 node bricks or 10 node
tetrahedra, through scikit-fem) on a `mesh.Mesh` and solves

- `static()`: deflection under acceleration, pressure, forces, a change of
  the temperature and the residual stress of the films,
- `modes()`: eigenfrequencies and mode shapes, with the stiffening or
  softening by the residual stress,
- `buckling()`: the factor on the residual stress at which the structure
  buckles,
- `stress()`: stresses at the nodes.

The theory is linear: small strains and rotations, no contact; `nonlinear`
takes the same model further. Residual
stress enters in two steps, as in any commercial code: a static solution
gives the stress that remains after the release, and this stress adds the
geometric stiffness to the modes.

`calculix` solves the same problems with CalculiX and returns the same
results, as a second opinion.
"""

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, eigsh, splu
from skfem import Basis, ElementHex2, ElementTetP2, MeshHex, MeshTet

from .mesh import _HEX
from .units import G

AXES = {"x": 0, "y": 1, "z": 2}


@dataclass
class Modes:
    """Eigenmodes.

    Parameters
    ----------
    frequency : ndarray, shape (k,)
        Eigenfrequencies [Hz]. A negative value marks an unstable mode
        (buckled): the stiffness is negative.
    shape : ndarray, shape (k, n, 3)
        Displacement of the mesh nodes, normalized to unit modal mass
        [1/sqrt(kg)].
    participation : ndarray, shape (k, 3)
        Participation factors of a uniform acceleration along x, y, z
        [sqrt(kg)]; their squares are the effective masses.
    mass : float
        Total mass [kg].
    dofs : ndarray, optional
        Mode shapes on all nodes of the elements.
    """

    frequency: np.ndarray
    shape: np.ndarray
    participation: np.ndarray
    mass: float
    dofs: np.ndarray = None

    def along(self, axis):
        """Number of the mode that moves most mass along an axis.

        Parameters
        ----------
        axis : {"x", "y", "z"}
            Direction.

        Returns
        -------
        mode : int
            Index into `frequency`.
        """
        return int(np.argmax(np.abs(self.participation[:, AXES[axis]])))

    @property
    def effective_mass(self):
        """Effective masses as a share of the total mass, shape (k, 3)."""
        return self.participation**2/self.mass


class ElasticModel:
    """Linear elasticity on a mesh.

    Parameters
    ----------
    mesh : mesh.Mesh
        The mesh; its `fixed` nodes do not move.
    fixed : ndarray of int or bool, optional
        Other fixed nodes instead.
    mirror : dict of str to float, optional
        Planes of symmetry, such as ``{"x": 0.0}`` for a mesh of one half: nodes
        there do not move across the plane. Loads, mass and capacitance are then
        those of the meshed part, and only symmetric modes appear.

    Attributes
    ----------
    K, M : scipy.sparse matrix
        Stiffness [N/m] and mass [kg] of all degrees of freedom, ordered
        node by node (x, y, z).
    nodes : ndarray, shape (N, 3)
        Nodes of the quadratic elements [µm]; the nodes of the mesh come
        first.
    free : ndarray of int
        Degrees of freedom that move.
    """

    def __init__(self, mesh, fixed=None, mirror=None):
        self.mesh = mesh
        brick = mesh.cells.shape[1] == 8
        if brick:
            from skfem.refdom import RefHex
            order = [int(np.nonzero((_HEX == q).all(1))[0][0]) for q in np.asarray(RefHex.p).T.astype(int)]
            sk, element, intorder = MeshHex, ElementHex2(), 4
        else:
            order, sk, element, intorder = [0, 1, 2, 3], MeshTet, ElementTetP2(), 3
        m = sk(mesh.points.T.copy(), mesh.cells[:, order].T.copy(), validate=False, sort_t=False)
        basis = Basis(m, element, intorder=intorder)
        self._edof = np.asarray(basis.element_dofs).T                                 # (m, nb)
        self._val = np.stack([np.broadcast_to(np.asarray(b[0]), basis.dx.shape) for b in basis.basis])
        self._grad = np.stack([np.broadcast_to(b[0].grad, (3,) + basis.dx.shape) for b in basis.basis])
        self._dx = basis.dx
        self._xq = np.asarray(basis.mapping.F(basis.X))                                # (3, m, nq)
        self.n_nodes = basis.N
        self.nodes = np.asarray(basis.doflocs).T
        nv = len(mesh.points)
        if not np.allclose(self.nodes[:nv], mesh.points):
            raise RuntimeError("unexpected numbering of the nodes")
        self._C = np.stack([b.material.C for b in mesh.bodies])
        self._rho = np.array([b.material.rho for b in mesh.bodies])
        self._group = None
        if brick:
            p = mesh.points[mesh.cells]
            key = np.c_[np.round(p[:, 1:] - p[:, :1], 6).reshape(len(p), -1), mesh.body]
            _, self._group, self._inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
            self._inverse = self._inverse.ravel()
        self._assemble()
        self._set_fixed(mesh.fixed if fixed is None else fixed)
        for axis, at in (mirror or {}).items():
            on = np.nonzero(np.abs(self.nodes[:, AXES[axis]] - at) < 1e-6)[0]
            if not len(on):
                raise ValueError(f"the mesh has no nodes at {axis} = {at}")
            self.free = np.setdiff1d(self.free, 3*on + AXES[axis])
        self._lu = None

    # ------------------------------------------------------------ set up
    def _set_fixed(self, fixed):
        fixed = np.asarray(fixed)
        nv = len(self.mesh.points)
        hold = np.zeros(nv, bool)
        hold[fixed] = True
        if not hold.any():
            raise ValueError("nothing holds the structure: mesh.fixed is empty")
        # a mid-side node is fixed when all corners of its edge or face are
        mask = np.zeros(self.n_nodes, bool)
        mask[:nv] = hold
        ed, c = self._edof, self.mesh.cells
        X = self.nodes
        k = self.mesh.cells.shape[1]
        held = np.nonzero(hold[c].any(1))[0]
        lo, hi = X[c].min(1), X[c].max(1)
        for e in held:
            corners, on = c[e], ed[e, k:]
            for q in on:
                if k == 8:
                    d = np.abs(X[corners] - X[q])
                    near = (d <= 0.51*(hi[e] - lo[e]) + 1e-9).all(1)
                else:
                    d = np.linalg.norm(X[corners][:, None] + X[corners][None] - 2*X[q], axis=2)
                    i, j = np.unravel_index(np.argmin(d + 1e9*np.eye(4)), d.shape)
                    near = np.zeros(4, bool)
                    near[[i, j]] = True
                if hold[corners[near]].all():
                    mask[q] = True
        self.fixed_nodes = np.nonzero(mask)[0]
        self.free = np.nonzero(~np.repeat(mask, 3))[0]

    def _B(self, e):
        """Strain matrices, shape (len(e), nq, 6, 3 nb), engineering shear."""
        g = self._grad[:, :, e]                                # (nb, 3, ne, nq)
        nb, _, ne, nq = g.shape
        B = np.zeros((ne, nq, 6, nb, 3))
        gx, gy, gz = (np.moveaxis(g[:, i], 0, -1) for i in range(3))
        B[:, :, 0, :, 0], B[:, :, 1, :, 1], B[:, :, 2, :, 2] = gx, gy, gz
        B[:, :, 3, :, 1], B[:, :, 3, :, 2] = gz, gy
        B[:, :, 4, :, 0], B[:, :, 4, :, 2] = gz, gx
        B[:, :, 5, :, 0], B[:, :, 5, :, 1] = gy, gx
        return B.reshape(ne, nq, 6, 3*nb)

    def _chunks(self, n, size=400):
        return (np.arange(i, min(i + size, n)) for i in range(0, n, size))

    def _assemble(self):
        body, dx, nb = self.mesh.body, self._dx, len(self._val)
        todo = self._group if self._group is not None else np.arange(len(body))
        Ke, Me = [], []
        for c in self._chunks(len(todo)):
            e = todo[c]
            B = self._B(e)
            ne, nq = B.shape[:2]
            CB = np.einsum("eab,eqbj->eqaj", self._C[body[e]], B, optimize=True)*dx[e][:, :, None, None]
            Ke.append(np.matmul(B.reshape(ne, nq*6, -1).transpose(0, 2, 1), CB.reshape(ne, nq*6, -1)))
            N = np.moveaxis(self._val[:, e], 0, -1)            # (ne, nq, nb)
            Me.append(np.matmul((N*(dx[e]*self._rho[body[e]][:, None])[..., None]).transpose(0, 2, 1), N))
        Ke, Me = np.concatenate(Ke), np.concatenate(Me)
        if self._group is not None:
            Ke, Me = Ke[self._inverse], Me[self._inverse]
        ed = self._edof
        self.K = _scatter(Ke, (3*ed[:, :, None] + np.arange(3)).reshape(len(ed), 3*nb), 3*self.n_nodes)
        self.M = self._vector(Me)

    def _vector(self, Se):
        """Scalar element matrices for all three components."""
        S = _scatter(Se, self._edof, self.n_nodes)
        return sparse.kron(S, sparse.identity(3), format="csc")

    def _factor(self):
        if self._lu is None:
            self._lu = _splu(self.K[self.free][:, self.free])
        return self._lu

    # ------------------------------------------------------------ loads
    def acceleration_load(self, a):
        """Inertial forces of a uniform acceleration.

        Parameters
        ----------
        a : sequence of 3 floats
            Acceleration of the structure's inertial force field [µm/s²]
            (the frame accelerates the other way).

        Returns
        -------
        f : ndarray
            Nodal forces [µN].
        """
        return self.M @ np.tile(np.asarray(a, float), self.n_nodes)

    def pressure_load(self, pressure, where):
        """Pressure on outer faces, pushing into the material.

        Parameters
        ----------
        pressure : float
            Pressure [MPa].
        where : callable
            ``where(x, n)`` selects faces by the centre x and the outward
            normal n, arrays of shape (k, 3).

        Returns
        -------
        f : ndarray
            Nodal forces [µN], exact for a constant pressure on flat faces.
        """
        faces, cell = self.mesh.surface()
        P = self.mesh.points[faces]
        nv = np.cross(P[:, 1] - P[:, 0], P[:, -1] - P[:, 0])
        A = np.linalg.norm(nv, axis=1)*(1 if faces.shape[1] == 4 else .5)
        n = nv/np.linalg.norm(nv, axis=1)[:, None]
        pick = np.nonzero(where(P.mean(1), n))[0]
        f = np.zeros((self.n_nodes, 3))
        for i in pick:
            nodes, w = self._face_nodes(cell[i], P[i], n[i])
            f[nodes] -= pressure*A[i]*w[:, None]*n[i]
        return f.ravel()

    def _face_nodes(self, e, P, n):
        """Nodes of an element on a face and their share of a constant load."""
        ed = self._edof[e]
        X = self.nodes[ed]
        size = np.ptp(P, axis=0).max()
        ed = ed[np.abs((X - P[0]) @ n) < 1e-6*size]
        X = self.nodes[ed]
        corner = (np.linalg.norm(X[:, None] - P[None], axis=2) < 1e-6*size).any(1)
        if len(P) == 4:                                         # Simpson's rule: 1/36, 4/36, 16/36
            middle = np.linalg.norm(X - P.mean(0), axis=1) < 1e-6*size
            return ed, np.where(corner, 1/36, np.where(middle, 16/36, 4/36))
        return ed, np.where(corner, 0, 1/3)

    def point_load(self, xyz, force):
        """A force on the node nearest to a point.

        Parameters
        ----------
        xyz : sequence of 3 floats
            Position [µm].
        force : sequence of 3 floats
            Force [µN].

        Returns
        -------
        f : ndarray
            Nodal forces [µN].
        """
        f = np.zeros((self.n_nodes, 3))
        f[np.argmin(((self.nodes - xyz)**2).sum(1))] = force
        return f.ravel()

    def _sigma0(self, e):
        """Residual stress before release at the quadrature points, Voigt."""
        b = self.mesh.body[e]
        s = np.array([q.stress for q in self.mesh.bodies])[b][:, None]
        g = np.array([q.gradient for q in self.mesh.bodies])[b][:, None]
        zm = np.array([(q.z0 + q.z1)/2 if q.z_mid is None else q.z_mid for q in self.mesh.bodies])[b][:, None]
        v = s + g*(self._xq[2][e] - zm)
        out = np.zeros(v.shape + (6,))
        out[..., 0] = out[..., 1] = v
        return out

    @property
    def has_residual_stress(self):
        """Whether any film has a residual stress or a stress gradient."""
        return any(b.stress or b.gradient for b in self.mesh.bodies)

    def residual_load(self):
        """Forces by which the residual stress deforms the released structure.

        Returns
        -------
        f : ndarray
            Nodal forces [µN].
        """
        f = np.zeros((self.n_nodes, 3))
        for e in self._chunks(len(self.mesh.cells)):
            fe = -np.einsum("eqaj,eqa,eq->ej", self._B(e), self._sigma0(e), self._dx[e], optimize=True)
            np.add.at(f, self._edof[e], fe.reshape(len(e), -1, 3))
        return f.ravel()

    def _expansion(self, e, temperature):
        """Stress at the quadrature points that would hold back the thermal expansion, Voigt."""
        s = np.stack([-temperature*b.material.cte*b.material.C[:, :3].sum(1) for b in self.mesh.bodies])
        return s[self.mesh.body[e]][:, None]

    def thermal_load(self, temperature):
        """Forces by which a change of the temperature deforms the structure.

        Parameters
        ----------
        temperature : float
            Change of the temperature, the same everywhere [K].

        Returns
        -------
        f : ndarray
            Nodal forces [µN].
        """
        f = np.zeros((self.n_nodes, 3))
        for e in self._chunks(len(self.mesh.cells)):
            fe = -np.einsum("eqaj,ea,eq->ej", self._B(e), self._expansion(e, temperature)[:, 0], self._dx[e],
                            optimize=True)
            np.add.at(f, self._edof[e], fe.reshape(len(e), -1, 3))
        return f.ravel()

    # ------------------------------------------------------------ solutions
    def solve(self, f):
        """Displacement under nodal forces.

        Parameters
        ----------
        f : ndarray
            Nodal forces [µN].

        Returns
        -------
        u : ndarray, shape (N, 3)
            Displacement of all nodes [µm]; the nodes of the mesh come
            first.
        """
        u = np.zeros(3*self.n_nodes)
        u[self.free] = self._factor().solve(np.asarray(f)[self.free])
        return u.reshape(-1, 3)

    def static(self, acceleration=None, load=None, residual=False, temperature=0.0):
        """Static deflection.

        Parameters
        ----------
        acceleration : sequence of 3 floats, optional
            Inertial load in units of g.
        load : ndarray, optional
            Further nodal forces, e.g. of `pressure_load()`.
        residual : bool
            Include the residual stress of the films.
        temperature : float
            Change of the temperature [K]. Held nodes stay where they are, as
            if on a body that does not expand.

        Returns
        -------
        u : ndarray, shape (N, 3)
            Displacement [µm].
        """
        f = np.zeros(3*self.n_nodes) if load is None else np.array(load, float)
        if acceleration is not None:
            f += self.acceleration_load(np.asarray(acceleration)*G)
        if residual:
            f += self.residual_load()
        if temperature:
            f += self.thermal_load(temperature)
        return self.solve(f)

    def _stress_q(self, u, e, residual, temperature=0.0):
        ue = u[self._edof[e]].reshape(len(e), -1)
        s = np.einsum("eab,eqbj,ej->eqa", self._C[self.mesh.body[e]], self._B(e), ue, optimize=True)
        s = s + self._sigma0(e) if residual else s
        return s + self._expansion(e, temperature) if temperature else s

    def stress(self, u, residual=False, temperature=0.0):
        """Stress at the nodes of the mesh, averaged over the elements.

        Parameters
        ----------
        u : ndarray, shape (N, 3)
            Displacement [µm].
        residual : bool
            Add the residual stress of the films (use it when `u` contains
            their deformation).
        temperature : float
            Change of the temperature that `u` contains [K].

        Returns
        -------
        stress : ndarray, shape (n, 6)
            xx, yy, zz, yz, xz, xy [MPa].
        """
        c = self.mesh.cells
        nv = len(self.mesh.points)
        out, count = np.zeros((nv, 6)), np.zeros(nv)
        # a linear fit over each element carries the stress to its corners
        for e in self._chunks(len(c)):
            s = self._stress_q(u, e, residual, temperature)
            self._to_corners(e, s, out, count)
        return out/count[:, None]

    def _to_corners(self, e, s, out, count):
        """Carry stresses at the quadrature points to the corners and add them up."""
        c = self.mesh.cells[e]
        x = np.moveaxis(self._xq[:, e], 0, -1)
        mid = x.mean(1, keepdims=True)
        x, p = x - mid, self.mesh.points[c] - mid
        A = np.einsum("eqi,eqj->eij", x, x)
        slope = np.linalg.solve(A, np.einsum("eqi,eqa->eia", x, s))
        np.add.at(out, c, s.mean(1)[:, None] + np.einsum("eki,eia->eka", p, slope))
        np.add.at(count, c, 1)

    def residual_state(self):
        """Deformation and stress after release.

        Returns
        -------
        u : ndarray, shape (N, 3)
            Displacement [µm].
        stress : ndarray, shape (n, 6)
            Stress at the nodes of the mesh [MPa].
        """
        u = self.static(residual=True)
        return u, self.stress(u, residual=True)

    def geometric_stiffness(self, u=None):
        """Geometric stiffness of the stress after release.

        Parameters
        ----------
        u : ndarray, optional
            Displacement after release, computed if not given.

        Returns
        -------
        Kg : scipy.sparse matrix
            To be added to `K`.
        """
        u = self.static(residual=True) if u is None else u
        Se = []
        for e in self._chunks(len(self.mesh.cells)):
            s = self._stress_q(u, e, True)
            S = s[..., [0, 5, 4, 5, 1, 3, 4, 3, 2]].reshape(s.shape[:2] + (3, 3))
            g = np.moveaxis(self._grad[:, :, e], (0, 1), (3, 2))         # (ne, nq, 3, nb)
            Sg = np.matmul(S, g)*self._dx[e][:, :, None, None]
            ne, nq, _, nb = g.shape
            Se.append(np.matmul(g.reshape(ne, -1, nb).transpose(0, 2, 1), Sg.reshape(ne, -1, nb)))
        return self._vector(np.concatenate(Se))

    def modes(self, n=6, prestress=True):
        """Eigenmodes of the lowest stiffness.

        Parameters
        ----------
        n : int
            Number of modes.
        prestress : bool
            Include the residual stress of the films.

        Returns
        -------
        modes : Modes
            Sorted by frequency.
        """
        I = self.free
        if prestress and self.has_residual_stress:
            K = (self.K + self.geometric_stiffness())[I][:, I]
            lu = _splu(K)
        else:
            K, lu = self.K[I][:, I], self._factor()
        M = self.M[I][:, I]
        op = LinearOperator(K.shape, matvec=lu.solve, dtype=float)
        v0 = np.random.default_rng(0).standard_normal(len(I))
        return self._pack(*eigsh(K, n, M, sigma=0, OPinv=op, v0=v0))

    def system(self, prestress=True):
        """Matrices for an analysis of one's own, e.g. in `gyro`.

        Parameters
        ----------
        prestress : bool
            Include the residual stress of the films.

        Returns
        -------
        system : gyro.System
            Stiffness, mass, Coriolis matrix, and the displacement of the
            nodes from the unknowns.
        """
        from .gyro import System
        I, n = self.free, 3*self.n_nodes
        K = self.K + self.geometric_stiffness() if prestress and self.has_residual_stress else self.K
        turn = sparse.csc_matrix(([-1.0, 1.0], ([0, 1], [1, 0])), (3, 3))           # z × displacement
        C = self.M @ sparse.kron(sparse.identity(self.n_nodes), turn, format="csc")
        T = sparse.identity(n, format="csc")[:, I]
        load = (self.M @ np.tile(np.eye(3), (self.n_nodes, 1)))[I]
        return System(K[I][:, I], self.M[I][:, I], C[I][:, I], T, load)

    def _pack(self, lam, V):
        """Sort, sign and expand eigenvectors."""
        I, n, o = self.free, len(lam), np.argsort(lam)
        lam, V = lam[o], V[:, o]
        U = np.zeros((n, 3*self.n_nodes))
        U[:, I] = V.T
        R = np.tile(np.eye(3), (self.n_nodes, 1))
        part = U @ (self.M @ R)
        sign = np.where(np.take_along_axis(part, np.abs(part).argmax(1)[:, None], 1)[:, 0] < 0, -1, 1)
        U = (U*sign[:, None]).reshape(n, -1, 3)
        f = np.sign(lam)*np.sqrt(np.abs(lam))/(2*np.pi)
        return Modes(f, U[:, :len(self.mesh.points)], part*sign[:, None], self.mass, U)

    @property
    def mass(self):
        """Mass of the structure, fixed parts included [kg]."""
        return float(self.M.sum()/3)

    def buckling(self, n=1):
        """Factors on the residual stress at which the structure buckles.

        Parameters
        ----------
        n : int
            Number of buckling modes.

        Returns
        -------
        factor : ndarray, shape (n,)
            Positive load factors, smallest first. Below 1 the released
            structure has buckled; infinity means no stress of this sign
            buckles it.
        shape : ndarray, shape (n, n_points, 3)
            Buckling shapes on the nodes of the mesh, largest displacement 1.
        """
        I = self.free
        Kg = self.geometric_stiffness()[I][:, I]
        K = self.K[I][:, I]
        lu = self._factor()
        # -Kg v = (1/factor) K v
        v0 = np.random.default_rng(0).standard_normal(len(I))
        op = LinearOperator(K.shape, matvec=lu.solve, dtype=float)
        mu, V = eigsh(-Kg, n, K, which="LA", Minv=op, v0=v0)
        o = np.argsort(-mu)
        U = np.zeros((n, 3*self.n_nodes))
        U[:, I] = V[:, o].T
        U = U.reshape(n, -1, 3)[:, :len(self.mesh.points)]
        U /= np.abs(U).max(axis=(1, 2), keepdims=True)
        with np.errstate(divide="ignore"):
            return np.where(mu[o] > 1e-12, 1/np.maximum(mu[o], 1e-300), np.inf), U

    def stiffness(self, axis, where=None):
        """Stiffness of the proof mass against its inertial force.

        Parameters
        ----------
        axis : {"x", "y", "z"}
            Direction of the load.
        where : callable, optional
            ``where(x)`` selects the loaded nodes (array of shape (n, 3)),
            e.g. those of the plate; by default the whole structure is
            loaded, springs included.

        Returns
        -------
        k : float
            Force divided by the displacement, averaged with the mass of the
            loaded part [N/m].
        """
        i = AXES[axis]
        F = np.zeros((self.n_nodes, 3))
        F[:, i] = self.acceleration_load(np.eye(3)[i]*G).reshape(-1, 3)[:, i]
        if where is not None:
            F[~where(self.nodes)] = 0
        u = self.solve(F.ravel())
        return float(F[:, i].sum()**2/(F[:, i] @ u[:, i]))


def von_mises(s):
    """Von Mises stress.

    Parameters
    ----------
    s : ndarray, shape (..., 6)
        Stress in Voigt notation.

    Returns
    -------
    s : ndarray, shape (...)
        Equivalent stress.
    """
    x, y, z, yz, xz, xy = np.moveaxis(np.asarray(s), -1, 0)
    return np.sqrt(((x - y)**2 + (y - z)**2 + (z - x)**2)/2 + 3*(yz**2 + xz**2 + xy**2))


def _scatter(Ke, edof, n):
    k = edof.shape[1]
    edof = edof.astype(np.int32)
    i, j = np.repeat(edof, k, axis=1).ravel(), np.tile(edof, (1, k)).ravel()
    return sparse.coo_matrix((Ke.ravel(), (i, j)), (n, n)).tocsc()


def _splu(K):
    return splu(K.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options={"SymmetricMode": True})
