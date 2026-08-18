"""2D Taylor-Green vortex.

Periodic domain [0, 2π]³. Initial conditions are the analytical TGV:
    u_x =  U₀ sin(x/L) cos(y/L) cos(z/L)
    u_y = -U₀ cos(x/L) sin(y/L) cos(z/L)

The vortex decays under viscosity; kinetic energy is written to tgv_energy.csv.
"""

import pathlib
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib as mpl
import matplotlib.image as plt_img
import numpy as np

from dimensional_lbm.bgk_lbm import BGKLBM, from_viscosity
from dimensional_lbm.conversion_mode import Dimensional, NonDimensional
from dimensional_lbm.lattices.d2q9 import D2Q9
from dimensional_lbm.lattices.d2q25 import D2Q25
from scenarios.scenario import Scenario

if TYPE_CHECKING:
	from dimensional_lbm.unit_system_if import ScalarQuantityDefinition


class TaylorGreenVortex(Scenario[BGKLBM]):
	def define(self, lbm: BGKLBM) -> None:
		N = 200 # grid resolution per side

		dx = lbm.us.quantity(1, "m")
		dt = lbm.us.quantity(1, "s")

		lbm.width = lbm.us.quantity(N, "m")
		lbm.height = lbm.us.quantity(N, "m")
		lbm.lattice = D2Q25(dx, dt)

		# Use periodic streaming in all directions
		lbm.stream = lbm.stream_periodic  # type: ignore[method-assign]

		# Taylor-Green initial velocity field
		xs = np.arange(N) * (2 * np.pi / N)  # [0, 2π)
		ys = np.arange(N) * (2 * np.pi / N)

		# Broadcast over (z, y, x)
		x = xs[np.newaxis, np.newaxis, :]
		y = ys[np.newaxis, :, np.newaxis]

		initial_density = lbm.us.quantity(1.0, "kg/m**3")
		lbm.density[:, :] = initial_density# * (1 + 1/4 * (np.sin(2*x) + np.sin(2 * y)))

		# Re = U₀ L / ν with L = N/(2π)
		U0 = lbm.us.quantity(0.5, "m/s")
		reynolds = 50.0
		L = lbm.us.quantity(N / (2 * np.pi), "m")
		viscosity = U0 * L / reynolds
		lbm.tau = from_viscosity(viscosity, lbm.lattice)

		u0_mag = lbm.us.magnitude(U0)
		lbm.u[:, :, 0] = lbm.us.quantity(u0_mag * (1 + np.cos(x) * np.sin(y)), "m/s")
		lbm.u[:, :, 1] = lbm.us.quantity(-u0_mag * np.sin(x) * np.cos(y), "m/s")

		self._energy_log: list[tuple[int, float]] = []

	def dump(self, lbm: BGKLBM, dump_dir: pathlib.Path) -> None:
		super().dump(lbm, dump_dir)

		ux = lbm.u[:, :, 0]
		uy = lbm.u[:, :, 1]
		# d u_y / dx - d u_x / dy
		vorticity = (np.gradient(uy, axis=1) - np.gradient(ux, axis=0)) / lbm.lattice.dx
		vorticity_mag = lbm.us.magnitude(vorticity)

		vorticity_scaled = 0.5 + vorticity_mag / max(np.max(np.abs(vorticity_mag)), 1e-12)

		cmap = mpl.colormaps["RdBu"]
		vor_rgba = cmap(vorticity_scaled)
		rgba_masked = np.where((lbm.boundary_geometry() > 0)[..., np.newaxis], (0, 0, 0, 1), vor_rgba)

		plt_img.imsave(pathlib.Path(dump_dir) / f"vorticity_{lbm.runs}.png", rgba_masked, dpi=600)


		vel = lbm.us.magnitude(lbm.us.dim(lbm.u, "m/s"))
		ke = 0.5 * float(np.mean(vel[:, :, 0]**2 + vel[:, :, 1]**2))
		self._energy_log.append((lbm.runs, ke))

	def post_run(self, lbm: BGKLBM) -> None:  # type: ignore[override]
		with Path("tgv_energy.csv").open("w") as f:
			f.write("step,kinetic_energy\n")
			f.writelines(f"{step},{ke}\n" for step, ke in self._energy_log)


if __name__ == "__main__":
	characteristic_quantities: list[ScalarQuantityDefinition] = [(1, "m"), (1, "s"), (1, "kg/m**3")]

	sim = TaylorGreenVortex(BGKLBM, characteristic_quantities, conversion_mode=NonDimensional)
	sim.run(5000, dump_period=50, dump_dir=Path("tgv"))
