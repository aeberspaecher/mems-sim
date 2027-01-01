"""MEMS design and simulation.

One set of parameters runs through the whole chain: layout, masks, process,
finite elements, transducers, the sensor and its yield. The modules only share data
types (`layout.Layout`, `geometry.Solid`, `mesh.Mesh`,
`rom.ReducedModel`), so each can be used alone or swapped for another tool.

Units everywhere: µm, µN, MPa, kg, s, V, pF (see `units`).
"""

__version__ = "0.13.0"

from . import units, materials, layout, elements, geometry, mesh, fem, nonlinear, frames  # noqa: E402
from . import process, drc, masks, electrostatics, damping, rom, reduction, scatter, calculix, devices  # noqa: E402
from . import variation, surrogate, yields, plates, piezo, piezoresistive, strength, gyro, circuit, recipe, study, wafer, package  # noqa: E402
from .layout import Layout
from .geometry import Solid
from .mesh import Mesh
from .fem import ElasticModel
from .process import Process
from .rom import ReducedModel, CoupledModel
from .reduction import FullModel
from .recipe import Recipe
