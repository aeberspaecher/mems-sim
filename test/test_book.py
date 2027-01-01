#!/usr/bin/env python

r"""Checks of the book in ``book/``.

Numbers printed in the text are compared with recomputed values. A check names a chapter or a solution, quotes a piece of its
LaTeX source with the number between two @ signs, and passes the value::

    says("ch04", r"(\SI{97}{\micro\metre})^3} = \SI{@5.6@}{\newton\per\metre}", k)

It fails if the passage is no longer in the source (the text was changed: update the check with it) or if the value does not
round to the printed one. The tolerance is 0.6 units of the last printed digit, or ``rel``, a relative tolerance, where the
text says "about".

The rest looks after figures, problems and the names of the notebooks.
"""

import functools
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from numpy import pi, sqrt
from scipy.integrate import quad
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
BOOK = ROOT/"book"

g = 9.81
eps0 = 8.8541878e-12
kT = 1.380649e-23*300
um = 1e-6
E, RHO = 160e9, 2330.  # polysilicon
NU_SI, E_SI = 0.064, 169e9  # silicon along <110>


@functools.lru_cache
def source(name):
    """Text of a chapter ("ch05") or its solutions ("sol05"), every run of white space as one blank."""
    folder, number = ("solutions", name[3:]) if name.startswith("sol") else ("chapters", name[2:])
    path, = (BOOK/folder).glob(f"ch{number}_*.tex")
    return re.sub(r"\s+", " ", path.read_text(encoding="utf-8"))


def parse(number):
    """Value and unit of the last digit of a printed number, such as 0.37 or 3.2e15."""
    mantissa, exponent = re.fullmatch(r"([-+]?[\d.]+)(?:e([-+]?\d+))?", number).groups()
    exponent = int(exponent or 0)
    return float(mantissa)*10.**exponent, 10.**(exponent - len(mantissa.partition(".")[2]))


def says(name, passage, value, rel=None):
    """The passage is in the source, and its number between @ signs agrees with the value."""
    before, number, after = passage.split("@")
    assert re.sub(r"\s+", " ", before + number + after) in source(name), f"not in {name}: {before + number + after}"
    printed, last = parse(number)
    tolerance = abs(printed)*rel if rel else 0.6*last
    assert abs(value - printed) <= tolerance, f"{name} prints {number}, computed {value:.6g}: {before + number + after}"


def folded(w, t, length):
    """Stiffness of four folded springs."""
    return 2*E*t*(w/length)**3


# the accelerometer of the whole book; its stiffness is that of the model of all beams
K = 5.55
M = 0.199e-9
W0 = sqrt(K/M)


def test_small_machines():
    says("ch01", r"$v = \sqrt{2gh} = \SI{@4.0@}{\metre\per\second}$", sqrt(2*g*0.8), rel=0.03)
    says("sol01", r"\si{\metre} = \SI{@3.5@}{\milli\metre}", sqrt(4*0.072/(RHO*g))*1e3)
    says("sol01", r"\SI{@9.9@}{\nano\metre}$ per $g$", g/(2*pi*5000)**2*1e9)
    says("sol01", r"\SI{@99@}{\per\second}$", sqrt(g/1e-3))
    says("sol01", r"$f_0 = \SI{@15.8@}{\hertz}$", sqrt(g/1e-3)/2/pi)


def test_materials():
    says("ch02", r"= \SI{@-176@}{\mega\pascal}", 73e3/0.83*(0.55 - 2.6)*1e-6*975)
    k = 160e9*4e-12/100e-6
    says("sol02", r"= \SI{@6400@}{\newton\per\metre}$", k)
    says("sol02", r"stretches by \SI{@15.6@}{\nano\metre}", 100e-6/k*1e9)
    stress = np.array([[80, 30], [30, 0]])
    low, high = np.linalg.eigvalsh(stress)
    says("sol02", r"are \num{@90@}", high)
    says("sol02", r"and \SI{@-10@}{\mega\pascal}", low)
    says("sol02", r"= \SI{@95.4@}{\mega\pascal}", sqrt(high**2 + low**2 - high*low))
    says("sol02", r"$\phi = \ang{@18.4@}$", np.degrees(np.arctan2(60, 80))/2)
    radius = 180e9*525e-6**2/(6*200e6*0.5e-6)
    says("sol02", r"= \SI{@83@}{\metre}", radius)
    says("sol02", r"$r^2/(2R) = \SI{@15@}{\micro\metre}$", 0.05**2/2/radius*1e6)
    says("sol02", r"$-E\alpha\Delta T = \SI{@-45@}{\mega\pascal}$", -160e3*2.8e-4)


def test_fabrication():
    says("ch03", r"the smallest line is \SI{@0.5@}{\micro\metre}", 0.7*0.365/0.5)
    says("ch03", r"$(1.85/2)^3 = @0.79@$", 0.925**3)
    says("ch03", r"$(2.15/2)^3 = @1.24@$", 1.075**3)
    window = 1000 + sqrt(2)*380
    says("sol03", r"= \SI{@1537@}{\micro\metre}$ wide", window)
    says("sol03", r"between the windows, @57@ fit", 1e5/(window + 200))
    says("sol03", r"vertical walls it is @83@,", 1e5//1200)
    says("sol03", r"$(83/57)^2 = @2.1@$", (83/57)**2)
    says("sol03", r"the area \SI{@28350@}{\milli\metre\squared}", pi*95**2, rel=1e-3)
    says("sol03", r"$(4/24)^2 = \SI{@2.8@}{\percent}$", 100/36)
    wall = 25*np.tan(np.radians(1))
    says("sol03", r"= \SI{@0.44@}{\micro\metre}$", wall)
    cube = quad(lambda s: (4 + 2*wall*s)**3, 0, 1)[0]
    says("sol03", r"= \SI{@88@}{\micro\metre\cubed}", cube)
    says("sol03", r"The spring is \SI{@38@}{\percent} stiffer", (cube/64 - 1)*100)


def test_beams():
    inertia = 10*2**3/12*um**4
    k = 3*E*inertia/(200*um)**3
    says("ch04", r"\SI{@6.67@}{\micro\metre^4}", inertia/um**4)
    says("ch04", r"$k = 3EI/L^3 = \SI{@0.40@}{\newton\per\metre}$", k)
    says("ch04", r"{(\SI{97}{\micro\metre})^3} = \SI{@5.6@}{\newton\per\metre}", folded(2*um, 2*um, 97*um))
    says("ch04", r"\SI{@26.6@}{\kilo\hertz}$", W0/2/pi/1e3)
    says("ch04", r"$J = \SI{@2.25@}{\micro\metre^4}$", 16/3*(1 - 0.63*(1 - 1/12)))
    stiffness = 1e-9*(2*pi*1e4)**2
    says("sol04", r"= \SI{@3.9@}{\newton\per\metre}$", stiffness)
    says("sol04", r"\SI{@109@}{\micro\metre}", (24*E*16/12*um**4/stiffness)**(1/3)*1e6)
    # crab leg: flexibility of two beams in series with a guided end
    full = np.zeros((3, 3))
    s, weight = np.polynomial.legendre.leggauss(4)
    for x, c in zip((s + 1)/2, weight/2):
        for m in ((0, x, 1), (-x, 1, 1)):  # moment per Fx, Fy, M0
            full += c*np.outer(m, m)
    stiff = np.linalg.inv(full)[:2, :2]
    says("sol04", r"$36\cdot5/24 = @7.5@$", stiff[0, 0])
    says("sol04", r"$36/8 = @4.5@$", abs(stiff[0, 1]))
    shear = 12/5*1.22
    says("sol04", r"this is \SI{@0.12@}{\percent}", shear*(2/97)**2*100)
    says("sol04", r"as it is high it is \SI{@12@}{\percent}", shear/25*100)
    says("sol04", r"$1 - 0.95^3 = \SI{@14@}{\percent}$", (1 - 0.95**3)*100)
    says("sol04", r"$1 - (2.9/3)^3 = \SI{@9.7@}{\percent}$", (1 - (2.9/3)**3)*100)


def test_plates():
    a, t, p = 1e-3, 20*um, 1e5
    d = E_SI*t**3/12/(1 - NU_SI**2)
    says("ch05", r"$D = \SI{@1.13e-4@}{\newton\metre}$", d)
    says("ch05", r"$w_0 = \SI{@1.1@}{\micro\metre}$", 0.00126*p*a**4/d*1e6)
    says("ch05", r"\cdot2500 = \SI{@77@}{\mega\pascal}$", 0.308*p*(a/t)**2/1e6)
    says("ch05", r"$2\pi^4 = @195@$", 2*pi**4)
    says("ch05", r"\SI{@1.5e-5@}{\newton\metre}", 180e9*(10*um)**3/12)
    says("sol05", r"= @0.00158@\,a^4$", 1/pi**2/64)
    says("sol05", r"\SI{@26@}{\percent} more", (1/pi**2/64/0.00126 - 1)*100)
    says("sol05", r"\cdot0.318 = @0.239@$", 0.75/pi)
    says("sol05", r"\SI{@22@}{\percent} less", (1 - 0.75/pi/0.308)*100)
    ratio = sqrt(100/0.308)
    says("sol05", r"$a/t = @18@$", ratio)
    says("sol05", r"$a = \SI{@270@}{\micro\metre}$", 15*ratio)
    says("sol05", r"(a/t)^4 = @0.009@$", 0.00126*12*(1 - NU_SI**2)/169e3*ratio**4)
    says("sol05", r"\cdot500^2 = @357@ .", 12*(1 - 0.22**2)*20/160e3*500**2)
    says("sol05", r"$u_0 = 0.37\,h = \SI{@0.73@}{\micro\metre}$", 2*sqrt(0.4/3))
    e1, e2 = 169/(1 - NU_SI**2), 73/(1 - 0.17**2)
    z = (e1*0.5 + e2*1.5)/(e1 + e2)
    says("sol05", r"\si{\micro\metre} = \SI{@0.81@}{\micro\metre}", z)
    both = e1*((1 - z)**3 + z**3)/3 + e2*((2 - z)**3 - (1 - z)**3)/3
    says("sol05", r"about this plane is @0.64@ of", both/(e1*8/12))


def test_vibration():
    shape = quad(lambda s: (3*s**2 - 2*s**3)**2, 0, 1)[0]
    says("ch06", r"\frac{13}{35} = @0.37@", shape)
    for beta, passage in ((1.875104, r"f_1 = @0.162@\,\frac{h}{L^2}"), (4.730041, r"f_1 = @1.03@\,\frac{h}{L^2}")):
        says("ch06", passage, beta**2/2/pi/sqrt(12))
    says("ch06", r"Its peak is \SI{@0.3@}{\hertz}", 15e3/5e4)
    q = 32768/1.6
    says("sol06", r"\num{@20500@}", q, rel=2e-3)
    says("sol06", r"= \SI{@0.20@}{\second}$ to", q/pi/32768)
    says("sol06", r"$1/(1 - 0.1^2) = @1.010@$", 1/0.99)
    modes = np.linalg.eigvalsh([[1, -1, 0], [-1, 2, -1], [0, -1, 1]])
    assert np.allclose(modes, [0, 1, 3], atol=1e-12)
    guess = 4*pi**2/sqrt(3)
    says("sol06", r"\frac{@22.8@}{L^2}", guess)
    says("sol06", r"The guess is \SI{@1.9@}{\percent}", (guess/4.730041**2 - 1)*100)


def test_limits():
    says("ch07", r"\SI{@613@}{\mega\pascal}$. Polished", 1431*10**(-6/16.3))
    says("ch07", r"\SI{@45@}{\mega\pascal} remain", 636*10**(-6/5.2))
    says("ch07", r"$1 - 1/\ee = \SI{@63@}{\percent}$", (1 - np.exp(-1))*100)
    critical = pi**2*E/3e6
    says("ch07", r"allows $L = \SI{@520@}{\micro\metre}$", sqrt(critical*4/7.8), rel=0.01)
    inertia = 25*0.5**3/12
    says("sol07", r"$I = 25\cdot0.5^3/12 = \SI{@0.26@}", inertia)
    says("sol07", r"$\sigma/\sigma_\mathrm c = (150/190)^2 - 1 = @-0.38@$", (150/190)**2 - 1)
    says("sol07", r"is \SI{@23.4@}{\mega\pascal}", critical*4/300**2)
    says("sol07", r"compression of \SI{@8.8@}{\mega\pascal}", critical*4/300**2*(1 - (150/190)**2))
    c = critical*4/500**2
    says("sol07", r"$\sigma_\mathrm c = \SI{@8.4@}{\mega\pascal}$", c)
    says("sol07", r"\sqrt{12/8.42 - 1} = \SI{@1.5@}{\micro\metre}$", 4/sqrt(3)*sqrt(12/c - 1))
    energy = K*(1*um)**2/2
    says("sol07", r"= \SI{@2.8@}{\pico\joule}$", energy*1e12)
    says("sol07", r"smaller than \SI{@28@}{\micro\metre\squared}", energy/0.1*1e12)
    says("sol07", r"$3.5^{-1/16} = @0.925@$", 3.5**(-1/16))
    says("sol07", r"$17^{1/16} = @1.19@$", 17**(1/16))


def test_electrostatics():
    x = g/W0**2
    says("ch08", r"$x = \SI{@0.35@}{\nano\metre}$", x*1e9)
    says("ch08", r"= \SI{@52@}{\atto\farad}", 2*96e-15*x/1.3e-6*1e18)
    k, area, gap = 2., 200e-6**2, 2e-6
    says("sol08", r"gives \SI{@3.7@}{\volt}", sqrt(8*k*gap**3/27/eps0/area))
    says("sol08", r"$V = \SI{@2.1@}{\volt}$", sqrt(0.0975*k*gap**3/eps0/area))
    says("sol08", r"$0.08/3 = \SI{@0.03@}{\micro\metre}$", 0.6/7.5/3)
    says("sol08", r"$ma = \SI{@39@}{\nano\newton}$", M*20*g*1e9)
    says("sol08", r"$V = \sqrt{2gma/C} = \SI{@1.9@}{\volt}$", sqrt(2*1.3e-6*M*20*g/27e-15))


def test_piezo():
    says("ch09", r"= @0.050@ .", 69e-11*0.936*77e6)
    says("sol09", r"$\pi_\mathrm lE = \SI{71.8e-11}{\per\pascal}\cdot\SI{169}{\giga\pascal} = @121@$", 71.8e-11*169e9)
    noise = sqrt(4*kT*2e3*1e3)
    says("sol09", r"= \SI{@0.18@}{\micro\volt}", noise*1e6)


def test_noise():
    q = M*W0/4.8e-6
    says("ch10", r"{\SI{4.8e-6}{\kilogram\per\second}} = @6.9@ .", q)
    says("ch10", r"trembles by \SI{@27@}{\pico\metre}", sqrt(kT/K)*1e12)
    says("ch10", r"has \SI{@9e-8@}{\kilogram\per\second}", 1.8e-5*1e-8/2e-6)
    says("ch10", r"now has \SI{@1e-4@}{\kilogram\per\second}", 0.42*1.8e-5*1e-4*(1e-4/2e-6)**3*1, rel=0.1)
    k = 1e-3*(2*pi)**2
    says("sol10", r"\SI{@0.039@}{\newton\per\metre}", k)
    says("sol10", r"\SI{@0.32@}{\nano\metre}", sqrt(kT/k)*1e9)


def test_circuits():
    eta, mass, w = 21.8e-9, 0.105e-9, 2*pi*20e3
    says("ch11", r"$L_\mathrm m = \SI{@220@}{\kilo\henry}$", mass/eta**2/1e3, rel=0.01)
    says("ch11", r"$C_\mathrm m = \SI{@286@}{\atto\farad}$", eta**2/(mass*w**2)*1e18, rel=0.01)
    says("ch11", r"$\eps_\mathrm r = 7.5$ has \SI{@1.1@}{\pico\farad}", eps0*7.5*1e-8/0.6e-6*1e12)
    pad = eps0*6400e-12/((2/3.9 + 0.6/7.5)*um)
    says("sol11", r"= \SI{@96@}{\femto\farad}", pad*1e15)
    says("sol11", r"= \SI{@6.8@}{\milli\volt}", 2e-15/(200e-15 + pad)*1e3)


def test_design_by_hand():
    """The seven steps of chapter 12."""
    w = 2*pi*10.7e3
    x = g/w**2
    says("ch12", r"moves by \SI{@2.2@}{\nano\metre} per $g$", x*1e9)
    says("ch12", r"\SI{@0.11@}{\micro\metre} at", 50*x*1e6)
    says("ch12", r"$C_0 \ge \SI{@46@}{\femto\farad}$", 100e-18*2e-6/2/x*1e15)
    cell = eps0*104e-6
    says("ch12", r"\SI{@0.92@}{\femto\farad}$", cell*1e15)
    c0 = 66e-15
    says("ch12", r"$C_0 = \SI{@66@}{\femto\farad}$", 42*1.7*cell*1e15)
    says("ch12", r"the signal is \SI{@143@}{\atto\farad}", 2*c0*x/2e-6*1e18)
    m = 70000e-12*2e-6*RHO
    says("ch12", r"$m = \SI{@0.33@}{\micro\gram}$", m*1e9)
    b = 1.53e-5*104e-6*(4.9/2)**3
    says("ch12", r"gives \SI{@2.4e-8@}{\kilogram\per\second} per gap", b, rel=0.05)
    says("ch12", r"\SI{@70@}{\micro\gee\per\sqrt{\hertz}}", sqrt(4*kT*3.2e-6)/m/g*1e6, rel=0.03)
    k = m*w**2
    says("ch12", r"$k = m\omega_0^2 = \SI{@1.5@}{\newton\per\metre}$", k)
    length = 2e-6*(2*E*2e-6/k)**(1/3)
    says("ch12", r"asks for $L = \SI{@150@}{\micro\metre}$", length*1e6, rel=0.01)
    says("ch12", r"$\sqrt{kg^2/2C_0} = \SI{@6.8@}{\volt}$", sqrt(folded(2*um, 2*um, 150*um)*4e-12/2/c0))
    says("ch12", r"about \num{@920@} times $g$", w**2*2e-6/g, rel=0.01)
    says("ch12", r"\SI{@21@}{\mega\pascal} in the springs", 3*E*2e-6*1e-6/length**2/2/1e6, rel=0.05)
    stop = 0.334e-9*(3000*g - w**2*um)
    says("sol12", r"= \SI{@8.3@}{\micro\newton}$", stop*1e6)


def test_finite_elements():
    """Lowest vibration of a bar, clamped at one end, with linear elements."""
    def error(n):
        h = 1/n
        k = (np.diag([2.]*(n - 1) + [1.]) - np.eye(n, k=1) - np.eye(n, k=-1))/h
        m = (np.diag([4.]*(n - 1) + [2.]) + np.eye(n, k=1) + np.eye(n, k=-1))*h/6
        return (sqrt(np.linalg.eigvals(np.linalg.solve(m, k)).real.min())/(pi/2) - 1)*100
    says("ch13", r"one element gives \SI{@10@}{\percent}", error(1))
    says("ch13", r"two give \SI{@2.6@}{\percent}", error(2))
    says("ch13", r"and four \SI{@0.6@}{\percent}", error(4))
    # two elements reduced to the shape of a force at the end, E = rho = A = L = 1
    V, K2, M2 = np.array([.5, 1]), 2*np.array([[2., -1], [-1, 1]]), np.array([[4., 1], [1, 2]])/12
    assert abs(V @ K2 @ V - 1) < 1e-12 and abs(V @ M2 @ V - 1/3) < 1e-12
    says("ch13", r"Its frequency is \SI{@10.3@}{\percent}", 100*(sqrt((V @ K2 @ V)/(V @ M2 @ V))/(pi/2) - 1))
    # ... and the shadow of the bar under its own weight: u = (3/8, 1/2), reduced (1/4, 1/2), error at a right angle to V
    u = np.linalg.solve(K2, [.5, .25])
    shadow = V*(V @ [.5, .25])/(V @ K2 @ V)
    assert np.allclose(u, [3/8, 1/2]) and np.allclose(shadow, [1/4, 1/2]) and abs(V @ K2 @ (u - shadow)) < 1e-12
    # the continuous bar: partial sums of its modes at rest, and the shapes x and x^3
    parts = np.cumsum(2/((np.arange(1, 3) - .5)*pi)**2)*100
    says("ch13", r"the first gives \SI{@81@}{\percent}", parts[0])
    says("ch13", r"the first two \SI{@90@}{\percent}", parts[1])
    K, M = np.array([[1, 1], [1, 9/5]]), np.array([[1/3, 1/5], [1/5, 1/7]])
    z = sqrt(np.sort(np.linalg.eigvals(np.linalg.solve(M, K)).real))
    assert np.allclose(z**4 - 45*z**2 + 105, 0, atol=1e-9)
    says("ch13", r"the first frequency to \SI{@0.03@}{\percent}", 100*(z[0]/(pi/2) - 1))
    says("ch13", r"the second frequency is \SI{@38@}{\percent}", 100*(z[1]/(3*pi/2) - 1))
    says("sol13", r"$z = @1.5712@$", z[0])
    says("sol13", r"$z = @6.522@$", z[1])
    for q in (.3, 1.2, 2.):
        small = np.ones(2) @ np.linalg.solve(K - q**2*M, np.ones(2))
        assert np.isclose(small, 1/(1 - q**2/(3 - q**2/(5 - q**2/7))))


def test_scatter():
    says("ch14", r"frequency scatters by \SI{@3.8@}{\percent}", 1.5*2.5)
    says("ch14", r"is \SI{\pm@11@}{\percent}", 4.5*2.5)
    says("ch14", r"a thousand trials this is \SI{@0.9@}{\percent}", sqrt(0.09/1000)*100)
    says("sol14", r"= \num{@9900@}", 0.99*0.01/1e-6)
    says("sol14", r"$\sqrt{4 + 25} = \SI{@5.4@}{\percent}$", sqrt(29))
    shares = np.array([0.5*7.5, 1.5*7.5, 1.5*12.5])
    says("sol14", r"shares are \num{@3.8@}", shares[0])
    says("sol14", r"and \SI{@19@}{\percent}", shares[2])
    assert abs((shares**2/(shares**2).sum())[2] - 0.72) < 0.02  # "three quarters"
    says("sol14", r"$\sqrt2\cdot\SI{0.2}{\percent} = \SI{@0.28@}{\percent}$", sqrt(2)*0.2)


def test_yield():
    says("ch15", r"would be \SI{@0.04@}{\percent}", sqrt(0.924*0.076/446250)*100)
    says("ch15", r"lies above \SI{@93@}{\percent}", 100*50/(50 + norm.ppf(0.975)**2))
    says("ch15", r"$3\delta/w$, and widen its gaps, which lowers it by $2\delta/g$. With $w = \SI{2}{\micro\metre}$"
         r" and $g = \SI{1.3}{\micro\metre}$ the two are $@1.50@\,\delta$", 3/2)
    says("ch15", r"$@1.54@\,\delta$", 2/1.3)
    says("sol15", r"1500/4000 + 0.10 = @0.475@$ euro", 1500/4000 + 0.1)
    says("sol15", r"$0.475/0.7 = @0.68@$", 0.475/0.7)
    says("sol15", r"$W < @1606@$ euro", (0.475/0.9*0.95 - 0.1)*4000, rel=2e-3)
    says("sol15", r"$f_0 = \SI{@22.3@}{\kilo\hertz}$", sqrt(12*g/6e-9)/2/pi/1e3)
    says("sol15", r"yield \SI{@98.8@}{\percent}", (1 - 2*norm.sf(2.5))*100)
    says("sol15", r"yield \SI{@93.3@}{\percent}", (norm.cdf(1.5) - norm.cdf(-3.5))*100)
    says("sol15", r"$6/\sqrt{10} = \SI{@1.9@}{\percent}$", 6/sqrt(10))
    says("sol15", r"$0.86^{20} = @0.049@$", 0.86**20)


def test_accelerometers():
    says("ch16", r"$\omega_0^2g = \num{@3700@}$", W0**2*1.3e-6/g, rel=0.01)
    says("ch16", r"has \SI{@11.7@}{\micro\gram}", RHO*0.25e-6*20e-6*1e9)
    w = 2*pi*3e3
    says("ch16", r"$k = \SI{@4.1@}{\newton\per\metre}$", 11.65e-9*w**2)
    says("ch16", r"$x = \SI{@28@}{\nano\metre}$ per $g$", g/w**2*1e9)
    # half sine without damping: largest response over all durations
    best = 0
    for r in np.linspace(0.5, 1.2, 15):  # duration in periods
        t = np.linspace(0, 2*r + 1, 1200)
        drive = lambda s: np.sin(pi*s/r)*(s < r)  # noqa: E731
        kernel = 2*pi*np.sin(2*pi*(t[:, None] - t[None]))*(t[:, None] > t[None])
        best = max(best, (kernel@drive(t)).max()*(t[1] - t[0]))
    says("ch16", r"the largest factor is @1.77@", best, rel=0.01)
    mass = RHO*600e-6*400e-6*20e-6
    says("sol16", r"= \SI{@11.2@}{\micro\gram}$", mass*1e9)
    says("sol16", r"\SI{@5.5e-12@}{\newton\metre}$", mass*g*50e-6)
    says("sol16", r"\SI{@3.1e-8@}{\newton\metre} per radian", mass*g*50e-6/np.radians(0.01))
    says("sol16", r"\si{\metre} = \SI{@19@}{\milli\metre}$", 0.3*g/(4*pi)**2*1e3)
    says("sol16", r"= \SI{@18@}{\metre}$", 0.5*g*1e-3*60**2)


def test_pressure_sensors():
    says("ch17", r"= \SI{@244@}{\mega\pascal}", 636*(1e-4*2.4/0.035)**(1/5.2))
    says("sol17", r"$1 - 33/140 = @0.76@$", 1 - 33/140)


def test_gyroscopes():
    x, w = 3.5e-6, 2*pi*15e3
    says("ch18", r"largest speed is \SI{@0.33@}{\metre\per\second}", x*w)
    rate = np.radians(1)
    says("ch18", r"moves the sense mass by \SI{@5@}{\pico\metre}", 0.64*x/(2*pi*1.2e3)*rate*1e12)
    says("sol18", r"$\Omega = 2\pi/\SI{6}{\second} = \SI{@1.05@}{\per\second}$", pi/3)
    says("sol18", r"$2Q\Delta f/f_\mathrm d = @270@$", 2e4*200/15e3, rel=0.02)
    says("sol18", r"against \SI{@108@}{\hertz}", 200*sqrt(1 - 1/sqrt(2)))
    says("sol18", r"$\omega = @0.54@\,\Delta\omega$", sqrt(1 - 1/sqrt(2)))
    says("sol18", r"$\sqrt{130/169} = @0.88@$", sqrt(130/169))


def test_mirrors_and_latches():
    says("ch19", r"more or less changes them by \SI{@15@}{\percent}", 3*0.3/6*100)
    top = 740*169e9*490*6**3/12*um**4*60e-6/3e-3**3*2*1e3  # two beams
    says("ch19", r"Qiu's formulas give @4.9@ and", top)
    says("ch19", r"and \SI{@2.45@}{\milli\newton}", top/2)
    says("sol19", r"\num{@24000@} times $g$", (2*pi*14e3)**2*np.radians(5)*0.35e-3/g, rel=0.02)
    says("sol19", r"$h_0 = 1.5\cdot2.31\cdot\SI{2}{\micro\metre} = \SI{@6.9@}{\micro\metre}$", 1.5*2.31*2)


def test_every_figure_is_there_and_used():
    used = set()
    for path in [*BOOK.glob("chapters/*.tex"), *BOOK.glob("frontmatter/*.tex"), *BOOK.glob("solutions/*.tex")]:
        used |= set(re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}", path.read_text(encoding="utf-8")))
    assert used == {p.stem for p in (BOOK/"figures"/"pdf").glob("*.pdf")}


def test_every_problem_has_a_solution():
    for n in range(1, 20):
        text = source(f"ch{n:02d}")
        problems = re.search(r"\\begin\{problems\}(.*?)\\end\{problems\}", text).group(1)
        titles = re.findall(r"\\item(?:\\label\{[^}]*\})?\s*\\emph\{(.*?)\.?\}", problems)
        solved = re.findall(r"\\sol\{(\d+\.\d+)\}\{(.*?)\.?\}", source(f"sol{n:02d}"))
        assert [s[0] for s in solved] == [f"{n}.{i + 1}" for i in range(len(titles))]
        assert titles, f"chapter {n}"


def test_notebook_names_are_up_to_date():
    files = [BOOK/"tex"/"notebooks.tex", BOOK/"tex"/"notebook_table.tex"]
    before = [f.read_text(encoding="utf-8") for f in files]
    subprocess.run([sys.executable, str(BOOK/"scripts"/"make_notebook_names.py")], check=True, capture_output=True)
    after = [f.read_text(encoding="utf-8") for f in files]
    for f, text in zip(files, before):
        f.write_text(text, encoding="utf-8")
    assert before == after, "run python book/scripts/make_notebook_names.py"


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__]))
