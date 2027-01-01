"""Reduced models: one moving mass with its transducers.

`ReducedModel` is the sensor as the circuit designer needs it: mass, spring
constant, damping and capacitors that depend on the displacement. It gives
the frequency response, noise, equilibrium and pull-in, and integrates the
motion in time. `ReducedModel.from_modes()` takes mass and spring constant
from an eigenmode of `fem` or `frames`.

Exports: `state_space()` for control toolboxes and `to_spice()` for ngspice,
so that the sensor can be simulated together with its readout circuit.
"""

from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from . import electrostatics as es
from .damping import brownian_acceleration
from .units import G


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

        def stable(V):
            return np.isfinite(self.equilibrium(acceleration, **dict.fromkeys(names, V)))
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


def _limit(capacitor, sign):
    """Distance to the nearest electrode in one direction."""
    if isinstance(capacitor, es.Sum):
        return min((_limit(p, sign) for p in capacitor.parts), default=np.inf)
    if isinstance(capacitor, es.Scaled):
        return _limit(capacitor.part, sign)
    return capacitor.gap if isinstance(capacitor, es.ParallelPlate) and capacitor.direction == sign else np.inf
