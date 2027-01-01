"""The unit system and physical constants.

Lengths are in µm, forces in µN, masses in kg and times in s. These units
fit together without conversion factors:

===============  =========  ==========================================
quantity         unit       because
===============  =========  ==========================================
stress           MPa        1 µN/µm² = 1 MPa
mass             kg         1 kg µm/s² = 1 µN
stiffness        N/m        1 µN/µm = 1 N/m
damping          kg/s       1 µN s/µm = 1 N s/m
energy           pJ         1 µN µm = 1 pJ
capacitance      pF         1 pF V² = 1 pJ
charge           pC         1 pF V = 1 pC
density          kg/µm³     2330 kg/m³ = 2.33e-15 kg/µm³
===============  =========  ==========================================

Multiply by a constant of this module to convert into the unit system
(``9.81*G`` is not needed: ``5*G`` is an acceleration of 5 g in µm/s²) and
divide by it to convert back (``f/KHZ``).
"""

G = 9.80665e6               #: standard gravity [µm/s²]
EPS0 = 8.8541878128e-6      #: vacuum permittivity [pF/µm] = [µN/V²]
KB = 1.380649e-11           #: Boltzmann constant [pJ/K]
MU_AIR = 1.82e-11           #: viscosity of air at 20 °C [MPa s]
MEAN_FREE_PATH_AIR = 0.067  #: mean free path in air at 101325 Pa and 20 °C [µm]
P_ATM = 0.101325            #: standard atmosphere [MPa]

NM = 1e-3                   #: nanometre [µm]
MM = 1e3                    #: millimetre [µm]
GPA = 1e3                   #: gigapascal [MPa]
KPA = 1e-3                  #: kilopascal [MPa]
PA = 1e-6                   #: pascal [MPa]
KHZ = 1e3                   #: kilohertz [Hz]
UG = 1e-9                   #: microgram [kg]
FF = 1e-3                   #: femtofarad [pF]
KG_M3 = 1e-18               #: kg/m³ [kg/µm³]
