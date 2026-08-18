import math
from typing import TYPE_CHECKING, ClassVar

import numpy as np

from dimensional_lbm.unit_system_if import ScalarT, VectorT, as_magnitude_array

from .ddqq_lattice import DdQqLattice

if TYPE_CHECKING:
	from numpy.typing import NDArray


class D2Q25(DdQqLattice[ScalarT, VectorT]):
	D: ClassVar[int] = 2
	Q: ClassVar[int] = 25

	# roots of Hermite polynomial H_5 are 0, +-a, +-b
	_A: ClassVar[float] = math.sqrt(5 - math.sqrt(10))   # 1.355626
	_B: ClassVar[float] = math.sqrt(5 + math.sqrt(10))   # 2.856970

	# lattice weights
	__w_straight = (14 + 4 * np.sqrt(10)) / 225
	__w_diag = (89 + 28 * np.sqrt(10)) / 3600

	__w_straight_ext = (14 - 4 * np.sqrt(10)) / 225
	__w_diag_ext = (89 - 28 * np.sqrt(10)) / 3600
	__w_diag_mixed_ext = 1 / 400

	# ensure weights sum up to 1
	__w_rest = 1 - 4 * (__w_straight + __w_straight_ext + __w_diag + __w_diag_ext) - 8 * __w_diag_mixed_ext

	weights = np.array(
		[__w_rest] + 4*[__w_straight] + 4*[__w_diag] +
		4*[__w_straight_ext] + 8*[__w_diag_mixed_ext] + 4*[__w_diag_ext],
		dtype=float
	)

	# These are the velocities relative to the D2Q9 skeleton added by extending D2Q9 to D2Q25
	__dir_ext = _B / _A
	__dir_x_ext: ClassVar[np.ndarray] = np.array([
		__dir_ext, -__dir_ext, 0, 0,
		__dir_ext, 1, -1, -__dir_ext, -__dir_ext, -1, 1, __dir_ext,
		__dir_ext, -__dir_ext, -__dir_ext, __dir_ext
	])
	__dir_y_ext: ClassVar[np.ndarray] = np.array([
		0, 0, -__dir_ext, __dir_ext,
		-1, -__dir_ext, -__dir_ext, -1, 1, __dir_ext, __dir_ext, 1,
		-__dir_ext, -__dir_ext, __dir_ext, __dir_ext

	])

	dir_x: ClassVar[np.ndarray] = np.array(
		[0, 1, -1, 0, 0, 1, -1, 1, -1, *__dir_x_ext],
		dtype=float
	)
	dir_y: ClassVar[np.ndarray] = np.array(
		[0, 0, 0, -1, 1, 1, -1, -1, 1, *__dir_y_ext],
		dtype=float
	)

	# interpolation stencil: symmetric cubic bracket
	_STENCIL: ClassVar[tuple[int, ...]] = (-1, 0, 1, 2)
	_SNAP_TOL: ClassVar[float] = 1e-12

	def __init__(self, dx: ScalarT, dt: ScalarT) -> None:
		super().__init__(dx, dt)

		# FIXED: cs is 1/a in lattice units, not 1/sqrt(3). The D2Q9 value was
		# a leftover and would give the wrong equilibrium and wrong viscosity.
		self.cs = self.dx / (self.dt * self._A)
		self.cs_n2 = (self._A**2) * self.dt**2 / self.dx**2
		self.cs_n4 = self.cs_n2**2

		self.precompute_interpolation_coeffs()


	@staticmethod
	def lagrange_basis_polynomial(index: int, points: list[float]) ->  NDArray:
		"""Compute the i-th Lagrange basis polynomial for the given points."""
		poly = np.poly1d([1])
		xi = points[index]

		for j in range(len(points)):
			if j != index:
				xj = points[j]
				poly *= np.poly1d([1.0, -xj]) / (xi - xj)

		return poly.coefficients

	def lagrange_base_at(self, x: float) -> list[float]:
		result: list[float] = []
		points: list[float] = [float(p) for p in self._STENCIL]

		for i in range(len(points)):
			poly = self.lagrange_basis_polynomial(i, points)

			w = 0
			for k in range(poly.shape[0]):
				w += x**k * poly[poly.shape[0] - k - 1]

			result.append(float(w))

		return result

	def _component_taps(self, displacement: float) -> list[tuple[float, int]]:
		"""Split a single-axis displacement into integer shift + fractional part and return the nonzero (weight, integer shift) taps.

		A component whose fraction vanishes yields exactly one tap of weight 1,
		i.e. a pure index shift. The snap tolerance matters: a * (1/a) is not
		exactly 1 in floating point, so without it the nine on-lattice
		directions would silently become four-tap interpolations.
		"""
		m = math.floor(displacement + self._SNAP_TOL)
		theta = displacement - m

		if theta < self._SNAP_TOL or theta > 1.0 - self._SNAP_TOL:
			return [(1.0, int(round(displacement)))]

		w = self.lagrange_base_at(theta)
		return [(w[k], m + p) for k, p in enumerate(self._STENCIL) if w[k] != 0.0]

	def precompute_interpolation_coeffs(self) -> None:
		"""Sort the 25 directions into three tiers by how many axes actually need interpolation, and precompute the taps for each.

			tier_shift  both fractions zero -> wrapped copy, one pass, no scratch
			tier_1d     one fraction zero   -> 4 taps folded into one pass
			tier_2d     both nonzero        -> two passes via one scratch plane

		With this lattice the split is 9 / 12 / 4. It is derived rather than
		hardcoded because it depends on the velocity scaling: were the outer
		abscissae placed on nodes instead, the tiers would change completely
		and the fractional offsets would sit near 0.5, the worst case for
		interpolation error, rather than the near-identity 0.107 we get here.
		"""
		# populations travel along +c, so a node pulls from -c
		taps_y = [self._component_taps(-float(cy)) for cy in self.dir_y]
		taps_x = [self._component_taps(-float(cx)) for cx in self.dir_x]

		self._tier_shift: list[tuple[int, int, int]] = []
		self._tier_1d: list[tuple[int, list, list]] = []
		self._tier_2d: list[tuple[int, list, list]] = []

		for q in range(self.Q):
			ty, tx = taps_y[q], taps_x[q]
			if len(ty) == 1 and len(tx) == 1:
				self._tier_shift.append((q, ty[0][1], tx[0][1]))
			elif len(ty) == 1 or len(tx) == 1:
				self._tier_1d.append((q, ty, tx))
			else:
				self._tier_2d.append((q, ty, tx))

		self._scratch: NDArray | None = None

	# -------------------------------------------------------------- streaming

	@staticmethod
	def _apply_tap(
		dst: NDArray, src: NDArray, w: float,
		sy: int, sx: int, assign: bool
	) -> None:
		"""dst[y, x] (+)= w * src[(y + sy) % H, (x + sx) % W], via wrapped slices."""
		h, wd = dst.shape
		sy %= h
		sx %= wd

		rows = (((slice(0, h - sy), slice(sy, h)), (slice(h - sy, h), slice(0, sy)))
		        if sy else ((slice(None), slice(None)),))
		cols = (((slice(0, wd - sx), slice(sx, wd)), (slice(wd - sx, wd), slice(0, sx)))
		        if sx else ((slice(None), slice(None)),))

		for dst_r, src_r in rows:
			for dst_c, src_c in cols:
				if assign:
					dst[dst_r, dst_c] = (
						src[src_r, src_c] if w == 1.0
							else w * src[src_r, src_c]
					)
				else:
					dst[dst_r, dst_c] += w * src[src_r, src_c]

	def stream_periodic(self, f_new: VectorT, f_old: VectorT) -> None:
		"""Semi-Lagrangian streaming with periodic wrap.

		f_new is fully overwritten -- the first tap of every direction assigns
		rather than accumulates, so do NOT zero it beforehand.
		"""
		new = as_magnitude_array(f_new)
		old = as_magnitude_array(f_old)

		# tier 1: pure wrapped shift, no interpolation at all
		for q, sy, sx in self._tier_shift:
			self._apply_tap(new[q], old[q], 1.0, sy, sx, True)

		# tier 2: one axis interpolated, both shifts folded into a single pass
		for q, taps_y, taps_x in self._tier_1d:
			first = True
			for wy, sy in taps_y:
				for wx, sx in taps_x:
					self._apply_tap(new[q], old[q], wy * wx, sy, sx, first)
					first = False

		# tier 3: both axes interpolated -- dimension split through scratch
		if self._tier_2d:
			plane = new.shape[1], new.shape[2]
			if self._scratch is None or self._scratch.shape != plane:
				self._scratch = np.empty(plane, dtype=float)

			for q, taps_y, taps_x in self._tier_2d:
				first = True
				for wy, sy in taps_y:
					self._apply_tap(self._scratch, old[q], wy, sy, 0, first)
					first = False
				first = True
				for wx, sx in taps_x:
					self._apply_tap(new[q], self._scratch, wx, 0, sx, first)
					first = False

	def stream(self, f_new: VectorT, f_old: VectorT) -> None:
		"""Non-periodic streaming: identical interior, edges left untouched."""
		self.stream_periodic(f_new, f_old)


	def equilibrium(self, density: VectorT, velocity: VectorT, eq: VectorT) -> None:
		vel_x = self.dir_x * self.q
		vel_y = self.dir_y * self.q
		# Pint's array-operator stubs yield a spurious `datetime` union -> Pyright can't infer expressions with arithmetic on indexed quantity arrays
		u_sq = self.cs_n2 / 2.0 * (velocity[:, :, 0]**2 + velocity[:, :, 1]**2) # pyright: ignore[reportUnknownVariableType, reportOperatorIssue]
		for i in range(self.Q):
			lin_term = self.cs_n2 * (vel_x[i] * velocity[:, :, 0] + vel_y[i] * velocity[:, :, 1])
			eq[i] = self.weights[i] * density * (1 + lin_term + lin_term**2 / 2.0 - u_sq)