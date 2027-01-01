"""Piezoelectric finite elements: voltage bends, bending gives charge.

`PiezoModel` extends `fem.ElasticModel` by the electric potential in all
bodies whose material is piezoelectric. Electrodes are surfaces of equal
potential::

    model = PiezoModel(mesh, {"bottom": ([rect(0, 0, 100, 20)], 10.0),
                              "top": ([rect(0, 0, 100, 20)], 10.5)})
    r = model.solve_coupled({"top": 1.0, "bottom": 0.0})
    r.u, r.charge["top"]

An electrode with the voltage None floats: it takes the potential at which
its charge is zero. `modes()` keeps all electrodes at their potential
(short circuit) or lets some float (open circuit); the difference of the
frequencies is the electromechanical coupling.

The quadratic elements of the mechanics carry the potential as well. Metal
films are ideal conductors, and the field outside the piezoelectric is left
out. Linear: no depolarization, no hysteresis.

`plates.Plate` is the fast model of the same physics for thin plates.
"""

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, eigsh

from .fem import ElasticModel, _splu
from .layout import as_polygons, inside, offset
from .units import EPS0, G


@dataclass
class PiezoResult:
    """A static solution.

    Parameters
    ----------
    u : ndarray, shape (N, 3)
        Displacement of all nodes [µm]; the nodes of the mesh come first.
    phi : ndarray, shape (N,)
        Potential [V], NaN outside the piezoelectric.
    charge : dict of str to float
        Charge of each electrode [pC].
    voltage : dict of str to float
        Potential of each electrode [V].
    """

    u: np.ndarray
    phi: np.ndarray
    charge: dict
    voltage: dict


class PiezoModel(ElasticModel):
    """Linear elasticity coupled with the electric field.

    Parameters
    ----------
    mesh : mesh.Mesh
        The mesh.
    electrodes : dict of str to tuple or callable
        For each electrode its polygons and the height of its surface
        ``(polygons, z)``, or a function ``where(x)`` that selects nodes
        from their positions, shape (n, 3).
    fixed : ndarray of int or bool, optional
        Other fixed nodes instead of ``mesh.fixed``.
    """

    def __init__(self, mesh, electrodes, fixed=None):
        super().__init__(mesh, fixed)
        active = np.array([b.material.e is not None for b in mesh.bodies])
        cells = np.nonzero(active[mesh.body])[0]
        if not len(cells):
            raise ValueError("no body of the mesh is piezoelectric")
        self._piezo_cells = cells
        nodes = np.unique(self._edof[cells])
        self.piezo_nodes = nodes
        self.electrodes = {}
        x, owner = self.nodes[nodes], np.full(len(nodes), -1)
        for k, (name, where) in enumerate(electrodes.items()):
            if callable(where):
                hit = np.asarray(where(x), bool)
            else:
                polygons, z = where
                hit = np.abs(x[:, 2] - z) < 1e-6
                hit[hit] = inside(x[hit, :2], offset(as_polygons(polygons), 1e-3))
            if not hit.any():
                raise ValueError(f"electrode {name!r} touches no piezoelectric material")
            if (owner[hit] >= 0).any():
                raise ValueError(f"electrode {name!r} touches another one")
            owner[hit] = k
            self.electrodes[name] = nodes[hit]
        # potentials of the nodes = P @ (electrodes, free nodes)
        inner = np.nonzero(owner < 0)[0]
        self._ne = len(self.electrodes)
        column = np.where(owner >= 0, owner, 0)
        column[inner] = self._ne + np.arange(len(inner))
        P = sparse.csc_matrix((np.ones(len(nodes)), (nodes, column)), (self.n_nodes, self._ne + len(inner)))
        Kup, Kpp = self._electric()
        self._P = P
        self.Kup, self.Kpp = (Kup @ P).tocsc(), (P.T @ Kpp @ P).tocsc()

    def _electric(self):
        """Coupling and dielectric matrices on all nodes."""
        ed, body = self._edof, self.mesh.body
        rows, cols, vals, rp, cp, vp = [], [], [], [], [], []
        e_all = [b.material.e for b in self.mesh.bodies]
        eps_all = [None if b.material.e is None else
                   EPS0*(b.material.eps if b.material.eps is not None else np.full(3, b.material.eps_r))
                   for b in self.mesh.bodies]
        for c in self._chunks(len(self._piezo_cells)):
            e = self._piezo_cells[c]
            g = np.moveaxis(self._grad[:, :, e], (0, 1), (3, 2))              # (ne, nq, 3, nb)
            dx = self._dx[e]
            pe = np.stack([e_all[b] for b in body[e]])
            ep = np.stack([eps_all[b] for b in body[e]])
            Kc = np.einsum("eqaj,eia,eqib,eq->ejb", self._B(e), pe, g, dx, optimize=True)
            Kd = np.einsum("eqia,ei,eqib,eq->eab", g, ep, g, dx, optimize=True)
            nb = ed.shape[1]
            du = (3*ed[e][:, :, None] + np.arange(3)).reshape(len(e), -1)
            rows.append(np.repeat(du, nb, 1).ravel())
            cols.append(np.tile(ed[e], (1, 3*nb)).ravel())
            vals.append(Kc.ravel())
            rp.append(np.repeat(ed[e], nb, 1).ravel())
            cp.append(np.tile(ed[e], (1, nb)).ravel())
            vp.append(Kd.ravel())
        n = self.n_nodes
        cat = np.concatenate
        return (sparse.coo_matrix((cat(vals), (cat(rows), cat(cols))), (3*n, n)).tocsc(),
                sparse.coo_matrix((cat(vp), (cat(rp), cat(cp))), (n, n)).tocsc())

    def _system(self, floating, K=None):
        """Matrix of the free displacements and the free potentials, factorized."""
        names = list(self.electrodes)
        for f in floating:
            if f not in names:
                raise KeyError(f"no electrode {f!r}; there are {', '.join(names)}")
        q = np.r_[[i for i, n in enumerate(names) if n in floating], np.arange(self._ne, self.Kpp.shape[0])].astype(int)
        I = self.free
        K = self.K if K is None else K
        A = sparse.bmat([[K[I][:, I], self.Kup[I][:, q]], [self.Kup[I][:, q].T, -self.Kpp[q][:, q]]], format="csc")
        # positive in the displacements, negative in the potentials: no pivoting is needed
        return _splu(A), q

    def solve_coupled(self, voltage, load=None, acceleration=None):
        """Static solution.

        Parameters
        ----------
        voltage : dict of str to float or None
            Potential of every electrode [V]; None lets it float without
            charge.
        load : ndarray, optional
            Nodal forces, e.g. of `pressure_load()` [µN].
        acceleration : sequence of 3 floats, optional
            Inertial load in units of g.

        Returns
        -------
        result : PiezoResult
            Displacement, potential and charges.
        """
        if set(voltage) != set(self.electrodes):
            raise ValueError(f"give the voltage of each electrode: {', '.join(self.electrodes)}")
        if all(v is None for v in voltage.values()):
            raise ValueError("at least one electrode needs a potential")
        names = list(self.electrodes)
        lu, q = self._system([n for n in names if voltage[n] is None])
        p = np.zeros(self.Kpp.shape[0])
        p[:self._ne] = [voltage[n] or 0.0 for n in names]
        f = np.zeros(3*self.n_nodes) if load is None else np.array(load, float)
        if acceleration is not None:
            f += self.acceleration_load(np.asarray(acceleration, float)*G)
        I = self.free
        x = lu.solve(np.r_[f[I] - self.Kup[I] @ p, self.Kpp[q] @ p])
        u = np.zeros(3*self.n_nodes)
        u[I] = x[:len(I)]
        p[q] = x[len(I):]
        charge = self.Kpp[:self._ne] @ p - self.Kup[:, :self._ne].T @ u
        phi = np.full(self.n_nodes, np.nan)
        phi[self.piezo_nodes] = (self._P @ p)[self.piezo_nodes]
        return PiezoResult(u.reshape(-1, 3), phi, dict(zip(names, map(float, charge))), dict(zip(names, map(float, p))))

    def capacitance(self, name, others=0.0):
        """Capacitance of an electrode against all others.

        Parameters
        ----------
        name : str
            The electrode.
        others : float
            Potential of the others [V].

        Returns
        -------
        C : float
            Charge per volt with the structure free to move [pF].
        """
        v = {n: others for n in self.electrodes}
        v[name] = others + 1.0
        return self.solve_coupled(v).charge[name]

    def modes(self, n=6, prestress=True, floating=()):
        """Eigenmodes with the electric field.

        Parameters
        ----------
        n : int
            Number of modes.
        prestress : bool
            Include the residual stress of the films.
        floating : sequence of str
            Electrodes in open circuit; the others keep their potential.

        Returns
        -------
        modes : Modes
            Sorted by frequency.
        """
        I = self.free
        K = self.K
        if prestress and self.has_residual_stress:
            K = K + self.geometric_stiffness()
        lu, q = self._system(floating, K)
        zero = np.zeros(len(q))
        M = self.M[I][:, I]
        op = LinearOperator(M.shape, matvec=lambda b: lu.solve(np.r_[np.ravel(b), zero])[:len(I)], dtype=float)
        lam, V = eigsh(K[I][:, I], n, M, sigma=0, OPinv=op, v0=np.random.default_rng(0).standard_normal(len(I)))
        return self._pack(lam, V)

    def modal_charge(self, modes, name):
        """Charge that a mode drives to a grounded electrode.

        Parameters
        ----------
        modes : Modes
            From `modes()` with this electrode not floating.
        name : str
            The electrode.

        Returns
        -------
        q : ndarray, shape (k,)
            Charge per modal amplitude [pC sqrt(kg)/µm]; equally the modal
            force per volt, so the modal amplitude at resonance is
            ``Q q V/(2 π f)²``.
        """
        k = list(self.electrodes).index(name)
        q = np.arange(self._ne, self.Kpp.shape[0])
        lu = _splu(self.Kpp[q][:, q])
        U = modes.dofs.reshape(len(modes.frequency), -1).T
        # the free potentials follow the motion
        phi = lu.solve(np.asarray(self.Kup[:, q].T @ U))
        return np.asarray(self.Kpp[k][:, q] @ phi - self.Kup[:, [k]].T @ U).ravel()


def coupling(short, open_):
    """Electromechanical coupling from two frequencies.

    Parameters
    ----------
    short, open_ : float
        Frequency with the electrode shorted, and open [Hz].

    Returns
    -------
    k2 : float
        Share of the energy that changes its form in a cycle.
    """
    return 1 - (short/open_)**2

