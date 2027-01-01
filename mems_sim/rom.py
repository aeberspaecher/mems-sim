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

    The equation is m x'' + b x' + k x = gain m a + Σ V²C'(x)/2, where a is
    the inertial acceleration on the mass.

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
    """

    mass: float
    stiffness: float
    damping: float = 0.0
    electrodes: dict = field(default_factory=dict)
    gain: float = 1.0
    name: str = "sensor"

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

    # ------------------------------------------------------------ voltages
    def _total(self, voltages):
        """One capacitor that stands for all electrodes at their voltages."""
        parts = [_Scaled(self.electrodes[n], V**2) for n, V in voltages.items() if V]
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
            return load/self.stiffness
        # follow the stable position while load and voltage are turned up
        x = 0.0
        for s in np.linspace(0, 1, 41)[1:]:
            for _ in range(50):
                F = s*(load + total.force(1.0, x)) - self.stiffness*x
                K = self.stiffness + s*total.softening(1.0, x)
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
        return replace(self, stiffness=self.stiffness + dk, electrodes={})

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
    def transient(self, t, acceleration=0.0, x0=0.0, v0=0.0, stop=None, **voltages):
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
        **voltages : float or callable
            Voltage of each electrode [V], or a function of the time.

        Returns
        -------
        x, v : ndarray
            Displacement [µm] and velocity [µm/s]; nan after the mass has
            hit a stop, e.g. after pull-in.
        """
        t = np.asarray(t, float)
        a = acceleration if callable(acceleration) else (lambda _: acceleration)
        drive = [(self.electrodes[n], V if callable(V) else (lambda _, V=V: V)) for n, V in voltages.items()]
        scale = 2*np.pi*abs(self.frequency)

        def rhs(s, y):
            x, v = y[0], y[1]*scale
            F = self.gain*self.mass*G*a(s) + sum(c.force(V(s), x) for c, V in drive)
            return [v, (F - self.damping*v - self.stiffness*x)/self.mass/scale]
        events = None
        if stop is None:
            total = es.Sum([c for c, _ in drive])
            stop = (-.999*_limit(total, -1), .999*_limit(total, 1))
        if np.isfinite(stop).any():
            def event(s, y):
                return min(y[0] - stop[0], stop[1] - y[0])
            event.terminal = True
            events = [event]
        r = solve_ivp(rhs, (t[0], t[-1]), [x0, v0/scale], t_eval=t, rtol=1e-7, atol=1e-10, events=events,
                      max_step=min(0.2/abs(self.frequency), (t[-1] - t[0])/10), method="LSODA")
        x, v = np.full(len(t), np.nan), np.full(len(t), np.nan)
        x[:r.y.shape[1]], v[:r.y.shape[1]] = r.y[0], r.y[1]*scale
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
                  f"-{c*k:.9g}*V(x)", "Rv v 0 1e15", f".ends {self.name}"]
        text = "\n".join(lines) + "\n"
        if path is not None:
            Path(path).write_text(text, encoding="ascii")
        return text


class _Scaled(es.Capacitor):
    """A capacitor times V², so that one unit voltage gives the force."""

    def __init__(self, part, factor):
        self.part, self.factor, self.limit = part, factor, part.limit

    def C(self, x=0.0):
        return self.factor*self.part.C(x)

    def dC(self, x=0.0):
        return self.factor*self.part.dC(x)

    def d2C(self, x=0.0):
        return self.factor*self.part.d2C(x)


def _limit(capacitor, sign):
    """Distance to the nearest electrode in one direction."""
    if isinstance(capacitor, es.Sum):
        return min((_limit(p, sign) for p in capacitor.parts), default=np.inf)
    if isinstance(capacitor, _Scaled):
        return _limit(capacitor.part, sign)
    return capacitor.gap if isinstance(capacitor, es.ParallelPlate) and capacitor.direction == sign else np.inf
