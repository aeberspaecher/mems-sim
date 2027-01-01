"""Gas damping and thermal noise.

Thin gas films damp MEMS far more than the material does. All functions
return damping coefficients b, force per velocity in kg/s:

- `squeeze_film()`: a plate that moves towards a wall and presses the gas
  out at its edges, with the compressibility that turns damping into a
  spring at high frequency,
- `perforated_plate()`: the same with a grid of holes,
- `slide_film()`: a plate that slides along a wall.

In gaps of about a micrometre the gas slips at the walls. The Knudsen
number, mean free path over gap, enters as a lower effective viscosity.

The formulas assume small motion and thin films; the error is easily 20 %,
so replace them by a measured quality factor when there is one.
`brownian_acceleration()` gives the noise that damping brings along.
"""

import numpy as np

from .units import G, KB, MEAN_FREE_PATH_AIR, MU_AIR, P_ATM


def mean_free_path(pressure=P_ATM):
    """Mean free path in air at room temperature.

    Parameters
    ----------
    pressure : float
        Pressure [MPa].

    Returns
    -------
    length : float
        Mean free path [µm].
    """
    return MEAN_FREE_PATH_AIR*P_ATM/pressure


def effective_viscosity(gap, pressure=P_ATM, mu=MU_AIR):
    """Viscosity of a thin film, lowered by slip at the walls.

    Veijola's fit, μ/(1 + 9.638 Kn^1.159), e.g. in arXiv:0802.3076.

    Parameters
    ----------
    gap : float
        Film thickness [µm].
    pressure : float
        Pressure [MPa].
    mu : float
        Viscosity in the bulk [MPa s].

    Returns
    -------
    mu : float
        Effective viscosity [MPa s].
    """
    return mu/(1 + 9.638*(mean_free_path(pressure)/gap)**1.159)


def squeeze_film(a, b, gap, frequency=0.0, pressure=P_ATM, mu=MU_AIR, edge=True, terms=401):
    """Squeeze film of a rectangular plate.

    The series solution of the linear Reynolds equation with open edges.

    Parameters
    ----------
    a, b : float
        Sides of the plate [µm].
    gap : float
        Film thickness [µm].
    frequency : float or ndarray
        Frequency [Hz].
    pressure : float
        Ambient pressure [MPa].
    mu : float
        Viscosity in the bulk [MPa s].
    edge : bool
        Lengthen both sides by 1.3 (1 + 3.3 Kn) gaps, an estimate for the
        flow around the edges that matters when the plate is not much wider
        than the gap.
    terms : int
        Highest order of the series across the short side.

    Returns
    -------
    damping : float or ndarray
        Damping coefficient [kg/s].
    stiffness : float or ndarray
        Spring constant of the trapped gas [N/m].
    """
    if edge:
        extra = 1.3*(1 + 3.3*mean_free_path(pressure)/gap)*gap
        a, b = a + extra, b + extra
    a, b = min(a, b), max(a, b)
    m = np.arange(1, terms + 1, 2)
    w = 2*np.pi*np.asarray(frequency, float)[..., None]
    c = pressure*gap**3*np.pi**2/(12*effective_viscosity(gap, pressure, mu))
    alpha, beta = 1j*w*gap + c*m**2/a**2, c/b**2
    # the sum over the long side in closed form
    z = np.pi/2*np.sqrt(alpha/beta)
    tanh = np.where(z.real > 300, 1, np.tanh(np.where(z.real > 300, 0, z)))
    Z = (8*a*b/(np.pi**2*m**2)*pressure/alpha*(1 - tanh/z)).sum(-1)
    w = w[..., 0]
    damping, stiffness = Z.real, -w*Z.imag
    return (float(damping), float(stiffness)) if np.ndim(frequency) == 0 else (damping, stiffness)


def perforated_plate(area, gap, hole, pitch, thickness, pressure=P_ATM, mu=MU_AIR):
    """Damping of a large plate with a grid of square holes.

    Every hole drains its own cell: Škvor's formula for the film and laminar
    flow through a square channel, lengthened for the flow into it. Edges of
    the plate are left out, so the result is an upper limit for small
    plates.

    Parameters
    ----------
    area : float
        Area of the outline [µm²], holes included.
    gap : float
        Film thickness [µm].
    hole, pitch : float
        Side and distance of the holes [µm].
    thickness : float
        Thickness of the plate [µm].
    pressure : float
        Pressure [MPa].
    mu : float
        Viscosity [MPa s].

    Returns
    -------
    damping : float
        Damping coefficient [kg/s].
    """
    cell = pitch**2
    q = hole**2/cell
    film = 12*effective_viscosity(gap, pressure, mu)*cell**2/(np.pi*gap**3)*(q/2 - q**2/8 - np.log(q)/4 - 3/8)
    slip = mean_free_path(pressure)/hole
    length = thickness + 3*np.pi/8*hole/np.sqrt(np.pi)
    channel = 28.45*mu/(1 + 7.57*slip)*length*cell**2/hole**4
    return float(area/cell*(film + channel))


def slide_film(area, gap, pressure=P_ATM, mu=MU_AIR):
    """Couette flow between sliding surfaces.

    Parameters
    ----------
    area : float
        Area [µm²].
    gap : float
        Film thickness [µm].
    pressure : float
        Pressure [MPa].
    mu : float
        Viscosity [MPa s].

    Returns
    -------
    damping : float
        Damping coefficient [kg/s], with slip at both walls.
    """
    return mu*area/gap/(1 + 2*mean_free_path(pressure)/gap)


def quality_factor(mass, damping, stiffness):
    """Quality factor of an oscillator.

    Parameters
    ----------
    mass : float
        Mass [kg].
    damping : float
        Damping coefficient [kg/s].
    stiffness : float
        Spring constant [N/m].

    Returns
    -------
    Q : float
        Quality factor.
    """
    return np.sqrt(mass*stiffness)/damping


def brownian_acceleration(mass, damping, temperature=300.0):
    """Acceleration that is equivalent to the thermal noise force.

    Parameters
    ----------
    mass : float
        Proof mass [kg].
    damping : float
        Damping coefficient [kg/s].
    temperature : float
        Temperature [K].

    Returns
    -------
    noise : float
        Amplitude density [g/√Hz].
    """
    # 4 kT b: pJ kg/s = µN µm kg/s = (µN)²/Hz
    return np.sqrt(4*KB*temperature*damping)/mass/G
