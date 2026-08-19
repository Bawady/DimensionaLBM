from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, ClassVar, Generic

from dimensional_lbm.unit_system_if import ScalarT, VectorT

if TYPE_CHECKING:
	import numpy as np


class DdQqLattice(ABC, Generic[ScalarT, VectorT]):
	D: ClassVar[int]
	Q: ClassVar[int]
	weights: ClassVar[np.ndarray]

	# lattice velocity direction vector (entries only 0,1)
	dir_x: ClassVar[np.ndarray]
	dir_y: ClassVar[np.ndarray]

	dx: ScalarT
	dt: ScalarT

	q: ScalarT

	# Gauss Hermite quadrature order of this lattice; corresponds to max. order of equilibrium distribution
	order: int

	cs: ScalarT
	cs_n2: ScalarT
	cs_n4: ScalarT

	def __init__(self, dx: ScalarT, dt: ScalarT, order: int|None = None) -> None:
		self.dx = dx
		self.dt = dt

		self.q = dx / dt

		self.order = len(self.dir_x)
		if order and order <= len(self.dir_x):
			self.order = order
		elif order:
			msg: str = f"Lattice D{self.D}Q{self.Q} only supports equilibrium up to order {len(self.dir_x)} but order {order} was set"
			raise ValueError(msg)

	def __init_subclass__(cls, **kwargs: object) -> None:
		"""Enforce that concrete lattice subclasses define the required class variables."""
		super().__init_subclass__(**kwargs)

		if not hasattr(cls, "D"):
			msg: str = f"{cls.__name__} must define a value for class variable 'D'"
			raise TypeError(msg)

		if not hasattr(cls, "Q"):
			msg = f"{cls.__name__} must define a value for class variable 'Q'"
			raise TypeError(msg)

		if not hasattr(cls, "weights") or not (cls.weights.ndim == 1 and cls.weights.size == cls.Q):
			msg = f"{cls.__name__} must set class variable 'weights' to one dimensional array of length {cls.Q}"
			raise TypeError(msg)

		if not hasattr(cls, "dir_x") or not (cls.dir_x.ndim == 1 and cls.dir_x.size == cls.Q):
			msg = f"{cls.__name__} must set class variable 'dir_x' to one dimensional array of length {cls.Q}"
			raise TypeError(msg)

		if not hasattr(cls, "dir_y") or not (cls.dir_y.ndim == 1 and cls.dir_y.size == cls.Q):
			msg = f"{cls.__name__} must set class variable 'dir_y' to one dimensional array of length {cls.Q}"
			raise TypeError(msg)

	@abstractmethod
	def stream_periodic(self, f_new: VectorT, f_old: VectorT) -> None:
		pass

	@abstractmethod
	def stream(self, f_new: VectorT, f_old: VectorT) -> None:
		pass

	# 'Kinetic theory representation of hydrodynamics: a way beyond the
	# Navier-Stokes equation' (Shan, Yuan & Chen 2006)
	def equilibrium(self, density: VectorT, velocity: VectorT, eq: VectorT) -> None:
		vel_x = self.dir_x * self.q
		vel_y = self.dir_y * self.q

		u_x = velocity[: ,:, 0]
		u_y = velocity[: ,:, 1]

		b = self.cs_n2 * (u_x**2 + u_y**2) # pyright: ignore[reportOperatorIssue]

		for i in range(self.Q):
			a = self.cs_n2 * (vel_x[i] * u_x + vel_y[i] * u_y)

			series = 1.0
			if self.order >= 1:
				p_prev, p_curr = 1.0, a
				series += p_curr
				factorial = 1.0
				for n in range(1, self.order):
					p_next = a * p_curr - n * b * p_prev
					factorial *= n+1
					series += p_next / factorial
					p_prev, p_curr = p_curr, p_next

			eq[i] = self.weights[i] * density * series

