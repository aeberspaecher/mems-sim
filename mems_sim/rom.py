"""Reduced models: moving masses with their transducers.

`ReducedModel` is the sensor as the circuit designer needs it: mass, spring
constant, damping and capacitors that depend on the displacement. It gives
the frequency response, noise, equilibrium and pull-in, and integrates the
motion in time. `ReducedModel.from_modes()` takes mass and spring constant
from an eigenmode of `fem` or `frames`.

`CoupledModel` has as many coordinates as needed: several modes, masses on
springs written down by hand, or a finite element model reduced by
`reduction`. Voltages, damping and the Coriolis force couple the coordinates.

Exports: `state_space()` for control toolboxes and `to_spice()` for ngspice,
so that the sensor can be simulated together with its readout circuit.
`circuit.Extraction.circuit()` puts both models into the lines and parasitic
capacitors of a layout.
"""

import re
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import eigh

from . import electrostatics as es
from .damping import brownian_acceleration
from .units import G, KB


@dataclass
class ReducedModel:
    """Mass, spring, damper and capacitors.

    The equation is m x'' + b x' + k x + k3 x³ = gain m a + Σ V²C'(x)/2, where a
    is the inertial acceleration on the mass.

    Parameters
    ----------
    mass : float
        Effective mass [kg].
    stiffness : float
        Spring constant [N/m].
    damping : float
        Damping coefficient [kg/s].
    electrodes : dict of str to electrostatics.Capacitor
        Transducers between the mass (at 0 V) and each electrode.
    gain : float
        Share of the acceleration that drives the mode.
    name : str
        Name, used for the SPICE subcircuit.
    cubic : float
        Cubic spring constant k3 [N/m/µm²], positive for a spring that stretches,
        e.g. from `nonlinear.clamped_cubic()` or `nonlinear.fit_spring()`.
    """

    mass: float
    stiffness: float
    damping: float = 0.0
    electrodes: dict = field(default_factory=dict)
    gain: float = 1.0
    name: str = "sensor"
    cubic: float = 0.0

    @classmethod
    def from_modes(cls, modes, axis, point=None, points=None, mode=None, **more):
        """Take one eigenmode.

        Parameters
        ----------
        modes : fem.Modes
            Eigenmodes.
        axis : {"x", "y", "z"}
            Direction of the displacement.
        point : int or sequence of int, optional
            Nodes whose mean displacement is x, e.g. those of the plate; by
            default the coordinate is the mass-weighted mean, so that the
            gain is that of a rigid body with the effective mass.
        points : ndarray of bool, optional
            The same as a mask.
        mode : int, optional
            Number of the mode, by default the one that moves most mass
            along the axis.
        **more
            Further fields of the model.

        Returns
        -------
        model : ReducedModel
            The model.
        """
        i = "xyz".index(axis)
        j = modes.along(axis) if mode is None else mode
        part = modes.participation[j, i]
        where = points if points is not None else point
        phi = part/modes.mass if where is None else float(np.mean(modes.shape[j][where, i]))
        m = 1/phi**2
        w2 = (2*np.pi*modes.frequency[j])**2*np.sign(modes.frequency[j])
        return cls(m, w2*m, gain=part*phi, **more)

    # ------------------------------------------------------------ basic numbers
    @property
    def frequency(self):
        """Undamped resonance [Hz], negative if the spring is unstable."""
        q = self.stiffness/self.mass
        return float(np.sign(q)*np.sqrt(abs(q))/(2*np.pi))

    @property
    def quality(self):
        """Quality factor."""
        return float(np.sqrt(self.mass*self.stiffness)/self.damping) if self.damping else np.inf

    def response(self, frequency):
        """Displacement per acceleration.

        Parameters
        ----------
        frequency : float or ndarray
            Frequency [Hz].

        Returns
        -------
        H : complex or ndarray
            Amplitude [µm/g], time dependence exp(+iωt).
        """
        w = 2*np.pi*np.asarray(frequency, float)
        return self.gain*self.mass*G/(self.stiffness - self.mass*w**2 + 1j*w*self.damping)

    def bandwidth(self):
        """Frequency at which the response has dropped by 3 dB.

        Returns
        -------
        f : float
            Frequency [Hz].
        """
        z = 1/(2*self.quality)
        q = 1 - 2*z**2
        return self.frequency*np.sqrt(q + np.sqrt(q**2 + 1))

    def noise(self, temperature=300.0):
        """Thermal noise as an acceleration.

        Parameters
        ----------
        temperature : float
            Temperature [K].

        Returns
        -------
        noise : float
            Amplitude density [g/√Hz].
        """
        return brownian_acceleration(self.mass, self.damping, temperature)/abs(self.gain)

    def _spring(self, x):
        return self.stiffness*x + self.cubic*x**3

    def backbone(self, amplitude):
        """Resonance at a large amplitude.

        Parameters
        ----------
        amplitude : float or ndarray
            Amplitude of the vibration [µm].

        Returns
        -------
        f : float or ndarray
            Frequency of the free vibration [Hz], from the first harmonic:
            f₀ √(1 + 3 k3 A²/4k).
        """
        return self.frequency*np.sqrt(1 + .75*self.cubic/self.stiffness*np.asarray(amplitude, float)**2)

    def amplitudes(self, frequency, force):
        """Steady amplitudes under a harmonic force, with the cubic spring.

        Parameters
        ----------
        frequency : float
            Frequency [Hz].
        force : float
            Amplitude of the force [µN].

        Returns
        -------
        amplitude : ndarray
            One or three amplitudes [µm], the smallest first; the middle one of three is
            unstable. First harmonic only.
        """
        w, c = 2*np.pi*frequency, .75*self.cubic
        d = self.stiffness - self.mass*w**2
        # cubic equation for the square of the amplitude
        q = np.roots([c**2, 2*c*d, d**2 + (self.damping*w)**2, -force**2] if c else [d**2 + (self.damping*w)**2, -force**2])
        q = q[(np.abs(q.imag) < 1e-9*np.abs(q).max()) & (q.real > 0)].real
        return np.sort(np.sqrt(q))

    # ------------------------------------------------------------ voltages
    def _total(self, voltages):
        """One capacitor that stands for all electrodes at their voltages."""
        parts = [es.Scaled(self.electrodes[n], V**2) for n, V in voltages.items() if V]
        return es.Sum(parts) if parts else None

    def equilibrium(self, acceleration=0.0, **voltages):
        """Position at rest.

        Parameters
        ----------
        acceleration : float
            Constant acceleration [g].
        **voltages : float
            Voltage of each electrode [V].

        Returns
        -------
        x : float
            Displacement [µm], nan if the mass has snapped in.
        """
        load = self.gain*self.mass*G*acceleration
        total = self._total(voltages)
        if total is None:
            if not self.cubic:
                return load/self.stiffness
            total = es.Sum([])
        # follow the stable position while load and voltage are turned up
        x = 0.0
        for s in np.linspace(0, 1, 41)[1:]:
            for _ in range(50):
                F = s*(load + total.force(1.0, x)) - self._spring(x)
                K = self.stiffness + 3*self.cubic*x**2 + s*total.softening(1.0, x)
                if K <= 0:
                    return np.nan
                step = F/K
                x += step
                if not -_limit(total, -1) < x < _limit(total, 1):
                    return np.nan
                if abs(step) < 1e-13:
                    break
            else:
                return np.nan
        return float(x)

    def pull_in(self, electrodes, acceleration=0.0, tol=1e-4):
        """Voltage at which the mass snaps in.

        Parameters
        ----------
        electrodes : str or sequence of str
            Electrodes that carry the same voltage.
        acceleration : float
            Constant acceleration [g].
        tol : float
            Relative accuracy.

        Returns
        -------
        V : float
            Pull-in voltage [V], infinity if there is none below 1 kV.
        """
        names = [electrodes] if isinstance(electrodes, str) else list(electrodes)
        return _pull_in(lambda V: np.isfinite(self.equilibrium(acceleration, **dict.fromkeys(names, V))), tol)

    def biased(self, **voltages):
        """The model linearized at constant voltages.

        Parameters
        ----------
        **voltages : float
            Voltage of each electrode [V].

        Returns
        -------
        model : ReducedModel
            With the softened spring; displacements count from the new rest
            position, electrodes are left out.
        """
        x = self.equilibrium(**voltages)
        if not np.isfinite(x):
            raise ValueError("the mass has snapped in at these voltages")
        total = self._total(voltages)
        dk = total.softening(1.0, x) if total else 0.0
        return replace(self, stiffness=self.stiffness + 3*self.cubic*x**2 + dk, cubic=0.0, electrodes={})

    def capacitance(self, name, acceleration=0.0, **voltages):
        """Capacitance of an electrode at a constant acceleration.

        Parameters
        ----------
        name : str
            Electrode.
        acceleration : float
            Acceleration [g].
        **voltages : float
            Voltage of each electrode [V].

        Returns
        -------
        C : float
            Capacitance [pF].
        """
        return float(self.electrodes[name].C(self.equilibrium(acceleration, **voltages)))

    # ------------------------------------------------------------ time
    def transient(self, t, acceleration=0.0, x0=0.0, v0=0.0, stop=None, bounce=None, **voltages):
        """Motion in time.

        Parameters
        ----------
        t : ndarray
            Times of the output [s].
        acceleration : float or callable
            Acceleration [g], or a function of the time.
        x0, v0 : float
            Displacement [µm] and velocity [µm/s] at the start.
        stop : (float, float), optional
            Mechanical stops [µm]; the motion ends there. By default the
            driven electrodes, less 0.1 % of the gap.
        bounce : float, optional
            Speed after hitting a stop divided by that before, 0 to 1. The motion
            goes on then.
        **voltages : float or callable
            Voltage of each electrode [V], or a function of the time.

        Returns
        -------
        x, v : ndarray
            Displacement [µm] and velocity [µm/s]; nan after the mass has
            hit a stop, e.g. after pull-in, unless it may `bounce`.
        """
        t = np.asarray(t, float)
        a = acceleration if callable(acceleration) else (lambda _: acceleration)
        drive = [(self.electrodes[n], V if callable(V) else (lambda _, V=V: V)) for n, V in voltages.items()]
        scale = 2*np.pi*abs(self.frequency)

        def rhs(s, y):
            x, v = y[0], y[1]*scale
            F = self.gain*self.mass*G*a(s) + sum(c.force(V(s), x) for c, V in drive)
            return [v, (F - self.damping*v - self._spring(x))/self.mass/scale]
        if stop is None:
            total = es.Sum([c for c, _ in drive])
            stop = (-.999*_limit(total, -1), .999*_limit(total, 1))
        events = []
        for side, at in ((-1, stop[0]), (1, stop[1])):
            if np.isfinite(at):
                def event(s, y, side=side, at=at):
                    return (at - y[0])*side
                event.terminal, event.direction = True, -1
                events.append(event)
        x, v = np.full(len(t), np.nan), np.full(len(t), np.nan)
        now, y, fast = t[0], np.array([x0, v0/scale]), 1e-3*max(abs(stop[0]) if np.isfinite(stop[0]) else 0,
                                                              abs(stop[1]) if np.isfinite(stop[1]) else 0)
        step = min(0.2/abs(self.frequency), (t[-1] - t[0])/10)
        while True:
            r = solve_ivp(rhs, (now, t[-1]), y, dense_output=True, rtol=1e-7, atol=1e-10, events=events or None,
                          max_step=step, method="LSODA")
            pick = (t >= now) & (t <= r.t[-1])
            if pick.any():
                x[pick], v[pick] = r.sol(t[pick])*np.array([[1.0], [scale]])
            if r.status != 1 or bounce is None or r.t[-1] >= t[-1]:
                return x, v
            now, y = r.t[-1], r.y[:, -1].copy()
            side = 1 if y[0] > (stop[0] + stop[1])/2 or not np.isfinite(stop[0]) else -1
            at = stop[1] if side > 0 else stop[0]
            y = np.array([at - side*1e-9, -bounce*y[1]])
            if abs(y[1]) < fast and rhs(now, [at, 0.0])[1]*side > 0:
                # too slow to leave: rest on the stop until the force turns
                later = np.r_[now, np.arange(now, t[-1], step/10)[1:], t[-1]]
                push = np.array([rhs(q, [at, 0.0])[1]*side for q in later])
                k = np.argmax(push <= 0) if (push <= 0).any() else len(later) - 1
                rest = (t >= now) & (t <= later[k])
                x[rest], v[rest] = at, 0.0
                now, y = later[k], np.array([at - side*1e-9, 0.0])
                if now >= t[-1]:
                    return x, v

    # ------------------------------------------------------------ export
    def state_space(self):
        """Linear state space model.

        Returns
        -------
        A, B, C, D : ndarray
            States displacement [µm] and velocity [µm/s], input acceleration
            [g], output displacement [µm]; e.g. for ``scipy.signal`` or
            ``control.ss``.
        """
        A = np.array([[0, 1], [-self.stiffness/self.mass, -self.damping/self.mass]])
        return A, np.array([[0], [self.gain*G]]), np.array([[1.0, 0]]), np.zeros((1, 1))

    def to_spice(self, path=None, parasitic=0.0):
        """SPICE subcircuit with electromechanical coupling (ngspice).

        Pins: ``acc`` (1 V per g), ``x`` (1 V per µm), ``mass`` (the
        potential of the proof mass) and one pin per electrode. The
        capacitors change with the motion, and the voltages on them drive
        it. There are no mechanical stops.

        Parameters
        ----------
        path : str or Path, optional
            File to write.
        parasitic : float
            Capacitance from each electrode to ground [pF].

        Returns
        -------
        text : str
            The subcircuit.
        """
        w = 2*np.pi*abs(self.frequency)
        pins = " ".join(self.electrodes)
        lines = [f"* mems-sim reduced model: f0 = {self.frequency:.6g} Hz, Q = {self.quality:.4g}",
                 "* V(acc) in g, V(x) in um, V(v) in um per 1/w0",
                 f".subckt {self.name} acc x mass {pins}".rstrip()]
        force = [f"{self.gain*self.mass*G:.9g}*V(acc)"]
        for n, c in self.electrodes.items():
            C, d = c.spice("V(x)")
            force.append(f"0.5*V({n},mass)*V({n},mass)*{d}")
            # pF to F; ngspice integrates the charge
            lines.append(f"C{n} {n} mass Q='1e-12*{C}*V({n},mass)'")
            if parasitic:
                lines.append(f"Cp{n} {n} 0 {parasitic:.9g}p")
        # dx/dt = w v,  dv/dt = F/(m w) - (b/m) v - w x, each on 1 nF
        c = 1e-9
        k = self.stiffness/(self.mass*w)
        lines += [f"Cx x 0 {c:g}", f"Bx 0 x I={c*w:.9g}*V(v)", "Rx x 0 1e15",
                  f"Cv v 0 {c:g}",
                  f"Bv 0 v I={c/(self.mass*w):.9g}*({'+'.join(force)})-{c*self.damping/self.mass:.9g}*V(v)"
                  f"-{c*k:.9g}*V(x)" + (f"-{c*self.cubic/(self.mass*w):.9g}*V(x)*V(x)*V(x)" if self.cubic else ""), "Rv v 0 1e15", f".ends {self.name}"]
        text = "\n".join(lines) + "\n"
        if path is not None:
            Path(path).write_text(text, encoding="ascii")
        return text


@dataclass
class CoupledModel:
    """Several coupled coordinates with their transducers.

    The equations are M q'' + (D + 2 Ω C) q' + K q = load · a + Σ r V²C'(x)/2, with the
    displacement x = r · q that an electrode sees. `outputs` gives names to
    the displacements of interest. The mechanics is linear; the forces of the
    electrodes are not.

    Parameters
    ----------
    mass, stiffness : ndarray, shape (n, n)
        Mass and stiffness matrix. For coordinates in µm these are kg and N/m.
    outputs : dict of str to ndarray, shape (n,)
        Rows r that give a displacement [µm] from the coordinates.
    damping : ndarray, shape (n, n), optional
        Damping matrix [kg/s]; `damped()` sets it from quality factors.
    load : ndarray, shape (n, 3), optional
        Force on each coordinate per inertial acceleration along x, y, z [kg].
    electrodes : dict, optional
        Name of each electrode and its capacitor: ``(capacitor, reading)``, or a list of such pairs.
        The reading is the name of an output or a dict of names to
        weights, such as ``{"lift": 1, "tilt": 0.5}``.
    coriolis : ndarray, shape (n, n), optional
        Coriolis matrix for a rotation about z [kg].
    basis : ndarray, shape (N, 3, n), optional
        Displacement of the nodes of the full model per coordinate.
    name : str
        Name of the SPICE subcircuit.
    """

    mass: np.ndarray
    stiffness: np.ndarray
    outputs: dict
    damping: np.ndarray = None
    load: np.ndarray = None
    electrodes: dict = field(default_factory=dict)
    coriolis: np.ndarray = None
    basis: np.ndarray = None
    name: str = "device"

    def __post_init__(self):
        self.mass, self.stiffness = np.array(self.mass, float), np.array(self.stiffness, float)
        n = len(self.mass)
        for key, shape in (("damping", (n, n)), ("coriolis", (n, n)), ("load", (n, 3))):
            v = getattr(self, key)
            setattr(self, key, np.zeros(shape) if v is None else np.array(v, float).reshape(shape))
        self.outputs = {k: np.array(r, float).reshape(n) for k, r in self.outputs.items()}
        bad = set(self.outputs) & set("xyz")
        if bad:
            raise ValueError("outputs cannot be called x, y or z: these are the directions of the acceleration")
        for name in self.electrodes:
            self._parts(name)

    def _row(self, reading):
        """Row of an output, or of a weighted sum of outputs."""
        if isinstance(reading, str):
            reading = {reading: 1.0}
        unknown = set(reading) - set(self.outputs)
        if unknown:
            raise KeyError(f"the model has no output {', '.join(sorted(unknown))}")
        return sum(w*self.outputs[k] for k, w in reading.items())

    def _parts(self, name):
        """Capacitors of an electrode with their rows."""
        if name not in self.electrodes:
            raise KeyError(f"the model has no electrode {name}")
        e = self.electrodes[name]
        return [(c, self._row(r)) for c, r in ([e] if isinstance(e, tuple) else e)]

    # ------------------------------------------------------------ modes
    def modes(self):
        """Undamped modes without voltages.

        Returns
        -------
        frequency : ndarray, shape (n,)
            Frequencies [Hz], negative for an unstable mode.
        shape : ndarray, shape (n, n)
            One mode per column, normalized to unit modal mass.
        """
        lam, V = eigh(self.stiffness, self.mass)
        return np.sign(lam)*np.sqrt(np.abs(lam))/(2*np.pi), V

    @property
    def frequency(self):
        """Frequencies of the modes [Hz]."""
        return self.modes()[0]

    def damped(self, quality):
        """The model with a quality factor for each mode.

        Parameters
        ----------
        quality : float or sequence of float
            Quality factor of all modes or of each.

        Returns
        -------
        model : CoupledModel
            With damping that does not couple the modes.
        """
        f, V = self.modes()
        W = self.mass @ V
        rate = 2*np.pi*np.abs(f)/np.broadcast_to(np.asarray(quality, float), f.shape)
        return replace(self, damping=(W*rate) @ W.T)

    def shape(self, q):
        """Displacement of the nodes of the full model.

        Parameters
        ----------
        q : ndarray, shape (n,)
            Coordinates, e.g. from `rest()` or a column of `modes()`.

        Returns
        -------
        u : ndarray, shape (N, 3)
            Displacement [µm]; for finite elements the nodes of the mesh
            come first.
        """
        if self.basis is None:
            raise ValueError("the model has no basis: it was not reduced from a larger one")
        return self.basis @ q

    # ------------------------------------------------------------ frequency
    def _drive(self, drive):
        return self.load[:, "xyz".index(drive)]*G if drive in ("x", "y", "z") else self._row(drive)

    def _solve(self, frequency, B, rate=0.0):
        """Coordinates for forces B, one matrix per frequency."""
        w = 2*np.pi*np.atleast_1d(np.asarray(frequency, float))[:, None, None]
        D = self.damping + 2*np.radians(rate)*self.coriolis
        return np.linalg.solve(self.stiffness - w**2*self.mass + 1j*w*D, np.broadcast_to(B, (len(w),) + B.shape))

    def response(self, frequency, output, drive, rate=0.0):
        """Displacement of an output per acceleration or force.

        Parameters
        ----------
        frequency : float or ndarray
            Frequency [Hz].
        output : str or dict
            Name of an output, or weights of several.
        drive : str or dict
            ``"x"``, ``"y"`` or ``"z"`` for an acceleration, else the output on
            which a force acts.
        rate : float
            Constant rotation about z [°/s].

        Returns
        -------
        H : complex or ndarray
            Amplitude [µm/g] or [µm/µN], time dependence exp(+iωt).
        """
        H = self._solve(frequency, self._drive(drive)[:, None], rate)[:, :, 0] @ self._row(output)
        return H if np.ndim(frequency) else complex(H[0])

    def noise(self, frequency, output, temperature=300.0):
        """Thermal motion of an output.

        Parameters
        ----------
        frequency : float or ndarray
            Frequency [Hz].
        output : str or dict
            Output.
        temperature : float
            Temperature [K].

        Returns
        -------
        noise : float or ndarray
            Amplitude density [µm/√Hz], one-sided.
        """
        # K, M and D are symmetric, so the response to a force on the output also collects all noise forces
        h = self._solve(frequency, self._row(output)[:, None])[:, :, 0]
        S = 4*KB*temperature*np.einsum("fi,ij,fj->f", h.conj(), self.damping, h).real
        return np.sqrt(S) if np.ndim(frequency) else float(np.sqrt(S[0]))

    # ------------------------------------------------------------ voltages
    def _forces(self, acceleration, forces):
        f = self.load @ np.asarray(acceleration, float)*G
        for k, F in (forces or {}).items():
            f = f + F*self._row(k)
        return f

    def _charged(self, voltages):
        """Capacitors, rows and voltages of the electrodes in use."""
        return [(c, r, V) for n, V in voltages.items() for c, r in self._parts(n) if callable(V) or V]

    def rest(self, acceleration=(0, 0, 0), forces=None, **voltages):
        """Coordinates at rest.

        Parameters
        ----------
        acceleration : sequence of 3 floats
            Constant acceleration [g].
        forces : dict of str to float, optional
            Forces on outputs [µN].
        **voltages : float
            Voltage of each electrode [V].

        Returns
        -------
        q : ndarray, shape (n,)
            Coordinates, nan if a part has snapped in.
        """
        f, on = self._forces(acceleration, forces), self._charged(voltages)
        if not on:
            return np.linalg.solve(self.stiffness, f)
        q, lost = np.zeros(len(f)), np.full(len(f), np.nan)
        # follow the stable position while load and voltage are turned up
        for s in np.linspace(0, 1, 41)[1:]:
            for _ in range(50):
                F, K = s*f - self.stiffness @ q, self.stiffness.copy()
                for c, r, V in on:
                    x = r @ q
                    F += s*c.force(V, x)*r
                    K += s*c.softening(V, x)*np.outer(r, r)
                try:
                    L = np.linalg.cholesky(K)
                except np.linalg.LinAlgError:
                    return lost
                step = np.linalg.solve(L.T, np.linalg.solve(L, F))
                q = q + step
                if any(not -_limit(c, -1) < r @ q < _limit(c, 1) for c, r, _ in on):
                    return lost
                if max(abs(r @ step) for r in [*self.outputs.values(), *(r for _, r, _ in on)]) < 1e-12:
                    break
            else:
                return lost
        return q

    def equilibrium(self, acceleration=(0, 0, 0), forces=None, **voltages):
        """Displacement of all outputs at rest.

        Parameters
        ----------
        acceleration, forces, **voltages
            As for `rest()`.

        Returns
        -------
        x : dict of str to float
            Displacements [µm], nan if a part has snapped in.
        """
        q = self.rest(acceleration, forces, **voltages)
        return {k: float(r @ q) for k, r in self.outputs.items()}

    def pull_in(self, electrodes, acceleration=(0, 0, 0), tol=1e-4):
        """Voltage at which a part snaps in.

        Parameters
        ----------
        electrodes : str or sequence of str
            Electrodes that carry the same voltage.
        acceleration : sequence of 3 floats
            Constant acceleration [g].
        tol : float
            Relative accuracy.

        Returns
        -------
        V : float
            Pull-in voltage [V], infinity if there is none below 1 kV.
        """
        names = [electrodes] if isinstance(electrodes, str) else list(electrodes)
        return _pull_in(lambda V: np.isfinite(self.rest(acceleration, **dict.fromkeys(names, V))).all(), tol)

    def biased(self, acceleration=(0, 0, 0), **voltages):
        """The model linearized at constant voltages.

        Parameters
        ----------
        acceleration : sequence of 3 floats
            Constant acceleration [g].
        **voltages : float
            Voltage of each electrode [V].

        Returns
        -------
        model : CoupledModel
            With the stiffness changed by the electrodes, which may couple
            modes; displacements count from the new rest position, electrodes
            are left out.
        """
        q = self.rest(acceleration, **voltages)
        if not np.isfinite(q).all():
            raise ValueError("a part has snapped in at these voltages")
        K = self.stiffness + sum(c.softening(V, r @ q)*np.outer(r, r) for c, r, V in self._charged(voltages))
        return replace(self, stiffness=K, electrodes={})

    def capacitance(self, name, acceleration=(0, 0, 0), **voltages):
        """Capacitance of an electrode at rest.

        Parameters
        ----------
        name : str
            Electrode.
        acceleration : sequence of 3 floats
            Constant acceleration [g].
        **voltages : float
            Voltage of each electrode [V].

        Returns
        -------
        C : float
            Capacitance [pF].
        """
        q = self.rest(acceleration, **voltages)
        return float(sum(c.C(r @ q) for c, r in self._parts(name)))

    def transduction(self, **voltages):
        """Charge that the motion moves at constant voltages.

        The same numbers are the forces on the coordinates per volt of a
        small further voltage.

        Parameters
        ----------
        **voltages : float
            Voltage of each electrode [V].

        Returns
        -------
        eta : dict of str to ndarray, shape (n,)
            For every electrode V dC/dq at rest, per coordinate [pC/µm = µN/V].
        """
        q = self.rest(**voltages)
        return {e: voltages.get(e, 0.0)*sum(float(c.dC(r @ q))*r for c, r in self._parts(e)) for e in self.electrodes}

    # ------------------------------------------------------------ time
    def _scaled(self):
        """Modes scaled so that 1 moves the output it moves most by 1 µm, and their squared circular frequencies."""
        f, V = self.modes()
        size = np.max([np.abs(r @ V) for r in self.outputs.values()], axis=0) if self.outputs else np.ones(len(f))
        size = np.where(size > 1e-6*size.max(), size, size.max()) if size.max() > 0 else np.ones(len(f))
        return V/size, np.sign(f)*(2*np.pi*f)**2

    def transient(self, t, acceleration=(0, 0, 0), forces=None, rate=0.0, start=None, **voltages):
        """Motion in time.

        Parameters
        ----------
        t : ndarray
            Times of the output [s].
        acceleration : sequence of 3 floats or callable
            Acceleration [g], or a function of the time that returns one.
        forces : dict of str to (float or callable), optional
            Forces on outputs [µN].
        rate : float or callable
            Rotation about z [°/s].
        start : ndarray, optional
            Coordinates at the start, e.g. from `rest()`; the structure is released there without velocity.
        **voltages : float or callable
            Voltage of each electrode [V].

        Returns
        -------
        x : dict of str to ndarray
            Displacement of each output [µm]; nan after a gap has closed
            to a thousandth.
        """
        def function(v):
            return v if callable(v) else (lambda _: v)
        t = np.asarray(t, float)
        P, w2 = self._scaled()
        # the modal mass differs from 1 by the scale
        inverse = P.T*(1/np.einsum("ij,ik,kj->j", P, self.mass, P))[:, None]
        D, C, load = inverse @ self.damping @ P, inverse @ self.coriolis @ P, inverse @ self.load*G
        a, W = function(acceleration), function(rate)
        push = [(inverse @ self._row(k), function(F)) for k, F in (forces or {}).items()]
        pull = [(c, r @ P, inverse @ r, function(V)) for c, r, V in self._charged(voltages)]
        n, scale = len(w2), np.sqrt(np.abs(w2))

        def rhs(s, y):
            q, v = y[:n], y[n:]*scale
            f = load @ np.asarray(a(s), float) - w2*q - D @ v
            turn = W(s)
            if turn:
                f -= 2*np.radians(turn)*(C @ v)
            for r, F in push:
                f += r*F(s)
            for c, r, back, V in pull:
                f += back*c.force(V(s), r @ q)
            return np.r_[v, f/scale]
        events = []
        for c, r, _, _ in pull:
            for side in (-1, 1):
                if np.isfinite(_limit(c, side)):
                    def event(s, y, r=r, side=side, at=.999*_limit(c, side)):
                        return at - side*(r @ y[:n])
                    event.terminal = True
                    events.append(event)
        q0 = np.zeros(n) if start is None else inverse @ self.mass @ np.asarray(start, float)
        step = min(.2/np.abs(scale/(2*np.pi)).min(), (t[-1] - t[0])/10)
        s = solve_ivp(rhs, (t[0], t[-1]), np.r_[q0, np.zeros(n)], t_eval=t, rtol=1e-7, atol=1e-10, events=events or None,
                      max_step=step, method="LSODA")
        if s.status < 0:
            raise RuntimeError(s.message)
        q = np.full((n, len(t)), np.nan)
        q[:, :s.y.shape[1]] = s.y[:n]
        return {k: r @ P @ q for k, r in self.outputs.items()}

    # ------------------------------------------------------------ export
    def state_space(self, drives=("x", "y", "z")):
        """Linear state space model.

        Parameters
        ----------
        drives : sequence of str
            Inputs: accelerations ``"x"``, ``"y"``, ``"z"`` [g] and forces on outputs [µN].

        Returns
        -------
        A, B, C, D : ndarray
            States are the coordinates and their velocities, the outputs are
            `outputs` in their order [µm].
        """
        n = len(self.mass)
        B = np.stack([self._drive(d) for d in drives], axis=1)
        low = np.linalg.solve(self.mass, np.c_[-self.stiffness, -self.damping, B])
        A = np.block([[np.zeros((n, n)), np.eye(n)], [low[:, :2*n]]])
        C = np.stack(list(self.outputs.values()))
        return A, np.r_[np.zeros_like(B), low[:, 2*n:]], np.c_[C, np.zeros_like(C)], np.zeros((len(C), B.shape[1]))

    def to_spice(self, path=None, parasitic=0.0):
        """SPICE subcircuit with one oscillator per mode (ngspice).

        Pins: ``ax``, ``ay``, ``az`` (1 V per g), ``rate`` (1 V per °/s),
        ``mass`` (the potential of the moving parts), ``x_...`` for each output
        (1 V per µm), and one pin per electrode. Connect inputs that are not
        used to ground. There are no mechanical stops.

        Parameters
        ----------
        path : str or Path, optional
            File to write.
        parasitic : float
            Capacitance from each electrode to ground [pF].

        Returns
        -------
        text : str
            The subcircuit.
        """
        own = [q for q in self.electrodes if re.fullmatch(r"(q|v|gap)\d+|a[xyz]|rate|mass", q, re.I)]
        if own:
            raise ValueError(f"the subcircuit has nodes of its own called {', '.join(own)}: rename these electrodes")
        P, w2 = self._scaled()
        inverse = P.T*(1/np.einsum("ij,ik,kj->j", P, self.mass, P))[:, None]
        D, C, load = inverse @ self.damping @ P, inverse @ self.coriolis @ P, inverse @ self.load*G
        w, n = np.sqrt(np.abs(w2)), len(w2)

        def total(terms):
            """Sum of (factor, expression), without what does not count."""
            top = max((abs(f) for f, _ in terms), default=0.0)
            return "+".join(f"({f:.9g})*{e}" for f, e in terms if abs(f) > 1e-12*top) or "0"
        lines = [f"* mems-sim coupled model, modes at {', '.join(f'{f:.6g}' for f in self.frequency)} Hz",
                 "* V(ax), V(ay), V(az) in g, V(rate) in deg/s, V(x_...) in um",
                 " ".join([f".subckt {self.name} ax ay az rate mass", *(f"x_{k}" for k in self.outputs), *self.electrodes])]
        lines += [f"Bx_{k} x_{k} 0 V={total([(v, f'V(q{j})') for j, v in enumerate(r @ P)])}" for k, r in self.outputs.items()]
        pull, i = [], 0
        for name in self.electrodes:
            charge = []
            for c, r in self._parts(name):
                # an inner node for the displacement keeps the expressions short
                lines.append(f"Bgap{i} gap{i} 0 V={total([(v, f'V(q{j})') for j, v in enumerate(r @ P)])}")
                cap, d = c.spice(f"V(gap{i})")
                charge.append(cap)
                pull.append((inverse @ r, f"0.5*V({name},mass)*V({name},mass)*{d}"))
                i += 1
            lines.append(f"C{name} {name} mass Q='1e-12*({'+'.join(charge)})*V({name},mass)'")
            if parasitic:
                lines.append(f"Cp{name} {name} 0 {parasitic:.9g}p")
        # dq/dt = w v,  dv/dt = (forces - D q' - 2 Ω C q' - w² q)/w, each on 1 nF
        c = 1e-9
        for j in range(n):
            # one source for each electrode: a sum of all would compare forces of different size
            terms = [(load[j, a]/w[j], f"V(a{'xyz'[a]})") for a in range(3)]
            drag = [(-D[j, k]*w[k]/w[j], f"V(v{k})") for k in range(n)]
            turn = [(-2*np.radians(1)*C[j, k]*w[k]/w[j], f"V(v{k})") for k in range(n)]
            lines += [f"Cq{j} q{j} 0 {c:g}", f"Bq{j} 0 q{j} I={c*w[j]:.9g}*V(v{j})", f"Rq{j} q{j} 0 1e15",
                      f"Cv{j} v{j} 0 {c:g}",
                      f"Bv{j} 0 v{j} I={c:g}*({total(terms)}+{total(drag)}+V(rate)*({total(turn)})-({w2[j]/w[j]:.9g})*V(q{j}))",
                      f"Rv{j} v{j} 0 1e15"]
            lines += [f"Bf{j}_{m} 0 v{j} I=({c*r[j]/w[j]:.9g})*{e}" for m, (r, e) in enumerate(pull) if r[j]]
        text = "\n".join(lines + [f".ends {self.name}"]) + "\n"
        if path is not None:
            Path(path).write_text(text, encoding="ascii")
        return text


def _pull_in(stable, tol):
    """Largest voltage at which ``stable(V)`` holds."""
    if not stable(0.0):
        return 0.0
    hi = 1.0
    while stable(hi):
        hi *= 2
        if hi > 1e3:
            return np.inf
    lo = hi/2 if hi > 1 else 0.0
    while hi - lo > tol*hi:
        mid = (lo + hi)/2
        lo, hi = (mid, hi) if stable(mid) else (lo, mid)
    return (lo + hi)/2


def _limit(capacitor, sign):
    """Distance to the nearest electrode in one direction."""
    if isinstance(capacitor, es.Sum):
        return min((_limit(p, sign) for p in capacitor.parts), default=np.inf)
    if isinstance(capacitor, es.Scaled):
        return _limit(capacitor.part, sign)
    return capacitor.gap if isinstance(capacitor, es.ParallelPlate) and capacitor.direction == sign else np.inf
