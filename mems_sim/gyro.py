"""Angular rate sensors: Coriolis coupling, quadrature, scale factor, noise.

`analyse()` takes a mechanical model, `frames.Frame` or `fem.ElasticModel`, and
holds its drive motion at a given amplitude. It returns how far the sense part
moves at the drive frequency for a rotation, and how far without one. The
second part is the quadrature error: unequal springs push the mass sideways in
step with the displacement, while the Coriolis force follows the velocity.

`RateSensor` is what remains: two coupled oscillators with the numbers a
circuit designer needs. It can also be filled with published values.

Only rotation about z and motion at the drive frequency are treated. Centrifugal
forces are left out.
"""

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy import optimize
from scipy.integrate import solve_ivp

from .fem import _splu
from .units import KB

DEG = np.pi/180


@dataclass
class System:
    """Matrices of a mechanical model in its own unknowns.

    Parameters
    ----------
    K, M : scipy.sparse matrix
        Stiffness [N/m] and mass [kg].
    C : scipy.sparse matrix
        Coriolis matrix [kg]: the force is ``-2 Ω C q'``.
    T : scipy.sparse matrix
        Gives the displacement of all nodes, ordered x, y, z node by node.
    load : ndarray, optional
        Forces of a uniform inertial field along x, y and z [µN per µm/s²].
    """

    K: object
    M: object
    C: object
    T: object
    load: object = None


@dataclass
class RateSensor:
    """Two oscillators coupled by the Coriolis force.

    Parameters
    ----------
    drive_frequency, sense_frequency : float
        Resonances [Hz].
    mass : float
        Mass that moves in the sense mode [kg].
    coupling : float
        Share of that mass that also moves in the drive mode. The Coriolis
        force is ``2 coupling mass Ω v``.
    amplitude : float
        Drive amplitude [µm].
    quadrature : float
        Motion of the sense part without rotation, as the rate that would
        cause the same amplitude [°/s].
    sense_quality : float
        Quality factor of the sense mode.
    """

    drive_frequency: float
    sense_frequency: float
    mass: float
    coupling: float = 1.0
    amplitude: float = 1.0
    quadrature: float = 0.0
    sense_quality: float = np.inf

    @property
    def split(self):
        """Sense minus drive frequency [Hz]."""
        return self.sense_frequency - self.drive_frequency

    def _H(self, w):
        ws = 2*np.pi*self.sense_frequency
        return 1/(ws**2 - w**2 + 1j*w*ws/self.sense_quality)

    def _force(self):
        """Coriolis force per mass and rate [µm/s² per °/s]."""
        return 2*self.coupling*2*np.pi*self.drive_frequency*self.amplitude*DEG

    def scale_factor(self, frequency=0.0):
        """Amplitude of the sense motion per rate.

        Parameters
        ----------
        frequency : float or ndarray
            Frequency at which the rate itself oscillates [Hz].

        Returns
        -------
        scale : float or ndarray
            Displacement after demodulation [µm per °/s].
        """
        w, wd = 2*np.pi*np.asarray(frequency, float), 2*np.pi*self.drive_frequency
        turn = np.exp(-1j*np.angle(self._H(wd)))
        both = self._H(wd + w)*turn + np.conj(self._H(wd - w)*turn)
        out = self._force()*np.abs(both)/2
        return out if np.ndim(frequency) else float(out)

    def bandwidth(self):
        """Frequency of the rate at which the signal has dropped by 3 dB.

        With separate modes it rises first, up to the split of the modes, and
        the value is where it leaves the band of ±3 dB.

        Returns
        -------
        f : float
            Frequency [Hz].
        """
        half = self.sense_frequency/2/self.sense_quality if np.isfinite(self.sense_quality) else 0.0
        top = 4*max(abs(self.split), half)
        f = np.linspace(0, top, 20001)
        q = self.scale_factor(f)/self.scale_factor()
        out = np.nonzero((q > np.sqrt(2)) | (q < np.sqrt(.5)))[0]
        return float(f[out[0]]) if len(out) else np.inf

    def noise(self, temperature=300.0):
        """Thermal noise of the sense mode as a rate.

        Parameters
        ----------
        temperature : float
            Temperature [K].

        Returns
        -------
        noise : float
            Amplitude density [°/s per √Hz], one-sided.
        """
        b = self.mass*2*np.pi*self.sense_frequency/self.sense_quality
        return float(np.sqrt(4*KB*temperature*b)/(self.mass*self._force()))

    def bias(self, phase=1.0):
        """Rate that appears without rotation when the demodulator is off.

        Parameters
        ----------
        phase : float
            Phase error of the demodulation [°].

        Returns
        -------
        rate : float
            False rate [°/s].
        """
        return self.quadrature*np.sin(np.radians(phase))

    def softened(self, stiffness):
        """The sensor with an electrostatic spring on the sense part.

        Parameters
        ----------
        stiffness : float
            Added spring constant, negative for a voltage across a gap, e.g.
            from `electrostatics.Capacitor.softening()` [N/m].

        Returns
        -------
        sensor : RateSensor
            The sense frequency moves. A quadrature given as a rate does not
            change, because force and Coriolis force feel the same spring.
        """
        f2 = self.sense_frequency**2 + stiffness/self.mass/(2*np.pi)**2
        if f2 <= 0:
            raise ValueError("the sense part has snapped in")
        return replace(self, sense_frequency=float(np.sqrt(f2)))

    def simulate(self, t, rate=0.0):
        """Motion of the sense part in time; the drive motion is a cosine.

        Parameters
        ----------
        t : ndarray
            Times [s], at least 10 per period of the drive.
        rate : float or callable
            Rate [°/s], or a function of the time.

        Returns
        -------
        x, y : ndarray
            Drive and sense displacement [µm].
        """
        t = np.asarray(t, float)
        W = rate if callable(rate) else (lambda _: rate)
        wd, ws, F = 2*np.pi*self.drive_frequency, 2*np.pi*self.sense_frequency, self._force()

        def rhs(s, q):
            a = F*(W(s)*np.sin(wd*s) + self.quadrature*np.cos(wd*s))
            return [q[1]*ws, a/ws - ws/self.sense_quality*q[1] - ws*q[0]]
        r = solve_ivp(rhs, (t[0], t[-1]), [0, 0], t_eval=t, rtol=1e-8, atol=1e-12, max_step=.1/self.drive_frequency,
                      method="DOP853")
        return self.amplitude*np.cos(wd*t), r.y[0]

    def demodulate(self, t, y, phase=0.0, periods=20):
        """Rate and quadrature from the motion.

        Parameters
        ----------
        t, y : ndarray
            Times at equal distances [s] and sense displacement [µm].
        phase : float
            Phase error [°].
        periods : int
            Length of the average in periods of the drive.

        Returns
        -------
        rate, quadrature : ndarray
            Both in °/s, as functions of the time.
        """
        wd = 2*np.pi*self.drive_frequency
        h = self._H(wd)*self._force()
        z = 2*y*np.exp(-1j*(wd*t + np.angle(h) + np.radians(phase)))/abs(h)
        n = max(int(round(periods/self.drive_frequency/(t[1] - t[0]))), 1)
        z = np.convolve(z, np.ones(n)/n, mode="same")
        return -z.imag, z.real


    def to_spice(self, path=None, name="gyro"):
        """SPICE subcircuit of both motions (ngspice).

        Pins: ``rate`` (1 V per °/s), ``x`` and ``y`` (1 V per µm).

        Parameters
        ----------
        path : str or Path, optional
            File to write.
        name : str
            Name of the subcircuit.

        Returns
        -------
        text : str
            The subcircuit.
        """
        wd, ws, c = 2*np.pi*self.drive_frequency, 2*np.pi*self.sense_frequency, 1e-9
        F = self._force()/ws
        text = "\n".join([
            f"* mems-sim rate sensor: drive {self.drive_frequency:.6g} Hz, sense {self.sense_frequency:.6g} Hz",
            f".subckt {name} rate x y",
            f"Bx x 0 V={self.amplitude:.9g}*cos({wd:.12g}*time)",
            f"Cy y 0 {c:g}", f"By 0 y I={c*ws:.9g}*V(v)", "Ry y 0 1e15", f"Cv v 0 {c:g}",
            f"Bv 0 v I={c*F:.9g}*(V(rate)*sin({wd:.12g}*time)+{self.quadrature:.9g}*cos({wd:.12g}*time))"
            f"-{c*ws/self.sense_quality:.9g}*V(v)-{c*ws:.9g}*V(y)", "Rv v 0 1e15", f".ends {name}"]) + "\n"
        if path is not None:
            Path(path).write_text(text, encoding="ascii")
        return text


def _points(model, where, axis):
    """Row vector that reads the mean displacement of some nodes."""
    xy = np.asarray(model.xy, float) if hasattr(model, "xy") else model.nodes
    hit = np.nonzero(where(xy))[0]
    if not len(hit):
        raise ValueError("no nodes at the chosen place")
    row = np.zeros(3*len(xy))
    row[3*hit + "xyz".index(axis)] = 1/len(hit)
    return row


def analyse(model, drive, sense, amplitude=1.0, axes="xy", drive_frequency=None, sense_frequency=None, modes=8):
    """Find the two modes and how they are coupled.

    The drive part is held at its amplitude, as an amplitude control does, and
    the motion of everything else follows from the equations of the whole model
    at the drive frequency. Damping does not enter, so the modes have to be
    further apart than their widths.

    Parameters
    ----------
    model : frames.Frame or fem.ElasticModel
        The mechanics.
    drive, sense : callable
        ``where(x)`` selects the nodes of the driven and of the sensing part;
        x has shape (n, 2) for a frame and (n, 3) for finite elements.
    amplitude : float
        Drive amplitude [µm].
    axes : str
        Directions of drive and sense motion.
    drive_frequency, sense_frequency : float, optional
        Resonances [Hz], by default those of the model. Giving them saves the
        search for the modes, e.g. for many slightly different devices.
    modes : int
        Number of modes among which the two are searched.

    Returns
    -------
    sensor : RateSensor
        With infinite quality factor; set it with ``dataclasses.replace()``.
    """
    s = model.system()
    d, c = (s.T.T @ _points(model, w, a) for w, a in ((drive, axes[0]), (sense, axes[1])))
    if drive_frequency is None or sense_frequency is None:
        o = model.modes(modes)
        nodes = o.shape if hasattr(model, "xy") else o.dofs.reshape(len(o.frequency), -1, 3)
        flat = nodes.reshape(len(nodes), -1)
        move = [np.abs(flat @ _points(model, w, a))/np.abs(o.frequency) for w, a in ((drive, axes[0]), (sense, axes[1]))]
        i, j = (int(np.argmax(q)) for q in move)
        if i == j:
            raise ValueError("drive and sense part move most in the same mode")
        drive_frequency = float(o.frequency[i]) if drive_frequency is None else drive_frequency
        sense_frequency = float(o.frequency[j]) if sense_frequency is None else sense_frequency
    # a hair beside the resonance, where the matrix can be factorized
    wd, ws = 2*np.pi*drive_frequency*(1 + 1e-6), 2*np.pi*sense_frequency
    lu = _splu(s.K - wd**2*s.M)
    push = lu.solve(d)

    def held(f):
        """Motion under forces f while the drive part does not move."""
        q = lu.solve(f)
        return q - push*(d @ q)/(d @ push)
    x = push*amplitude/(d @ push)
    still = c @ x
    turning = c @ held(2*wd*DEG*(s.C @ x))                     # per °/s, 90° behind
    # the force at the sense part that moves it by 1 µm, with its resonance known
    mass = 1/(c @ held(c))/(ws**2 - wd**2)
    coupling = turning*(ws**2 - wd**2)/(2*wd*amplitude*DEG)
    return RateSensor(drive_frequency, sense_frequency, float(mass), float(coupling), amplitude, float(still/turning))


def spring_coupling(quadrature, mass, drive_frequency, coupling=1.0):
    """Stiffness between x and y that belongs to a quadrature.

    Parameters
    ----------
    quadrature : float
        Quadrature [°/s].
    mass : float
        Mass of the sense mode [kg].
    drive_frequency : float
        Drive frequency [Hz].
    coupling : float
        As in `RateSensor`.

    Returns
    -------
    k : float
        Force along y per displacement along x [N/m].
    """
    return -quadrature*DEG*2*coupling*mass*2*np.pi*drive_frequency


def matching_voltage(sensor, capacitor, split=0.0):
    """Voltage that brings the sense mode down to the drive mode.

    Parameters
    ----------
    sensor : RateSensor
        The sensor without voltage.
    capacitor : electrostatics.Capacitor
        All electrodes that carry the voltage.
    split : float
        Wanted distance of the modes [Hz].

    Returns
    -------
    V : float
        Voltage [V].
    """
    def gap(V):
        f2 = sensor.sense_frequency**2 + capacitor.softening(V)/sensor.mass/(2*np.pi)**2
        return f2 - (sensor.drive_frequency + split)**2
    if gap(0.0) <= 0:
        raise ValueError("the sense mode already lies below")
    hi = 1.0
    while gap(hi) > 0:
        hi *= 2
        if hi > 1e4:
            raise ValueError("no voltage reaches the drive mode")
    return float(optimize.brentq(gap, 0, hi))
