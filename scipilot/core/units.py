"""Consistent unit systems and dimensional analysis.

Explicit crash solvers (Radioss, LS-DYNA) have no built-in units: they only require
that mass, length and time are chosen consistently, and every derived quantity
follows. In kg-mm-ms, for example, stress comes out in GPa and force in kN. Mixing
two systems produces errors of 10^3 or more that never crash the code, so every
array in SciPilot carries its Quantity and the UnitSystem it is expressed in.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

# SI value of one unit of each base dimension.
MASS_UNITS = {"kg": 1.0, "g": 1e-3, "t": 1e3}
LENGTH_UNITS = {"m": 1.0, "mm": 1e-3}
TIME_UNITS = {"s": 1.0, "ms": 1e-3, "us": 1e-6}


class Quantity(str, Enum):
    DIMENSIONLESS = "dimensionless"
    STRAIN = "strain"
    MASS = "mass"
    LENGTH = "length"
    TIME = "time"
    VELOCITY = "velocity"
    ACCELERATION = "acceleration"
    FORCE = "force"
    STRESS = "stress"
    ENERGY = "energy"
    DENSITY = "density"
    UNKNOWN = "unknown"  # present in the source but not identified; never converted


# Exponents of (mass, length, time).
DIMENSIONS: dict[Quantity, tuple[int, int, int]] = {
    Quantity.DIMENSIONLESS: (0, 0, 0),
    Quantity.STRAIN: (0, 0, 0),
    Quantity.MASS: (1, 0, 0),
    Quantity.LENGTH: (0, 1, 0),
    Quantity.TIME: (0, 0, 1),
    Quantity.VELOCITY: (0, 1, -1),
    Quantity.ACCELERATION: (0, 1, -2),
    Quantity.FORCE: (1, 1, -2),
    Quantity.STRESS: (1, -1, -2),
    Quantity.ENERGY: (1, 2, -2),
    Quantity.DENSITY: (1, -3, 0),
}

SI_UNIT_NAMES = {
    Quantity.DIMENSIONLESS: "1", Quantity.STRAIN: "1", Quantity.MASS: "kg",
    Quantity.LENGTH: "m", Quantity.TIME: "s", Quantity.VELOCITY: "m/s",
    Quantity.ACCELERATION: "m/s^2", Quantity.FORCE: "N", Quantity.STRESS: "Pa",
    Quantity.ENERGY: "J", Quantity.DENSITY: "kg/m^3",
}


@dataclass(frozen=True)
class UnitSystem:
    mass: str
    length: str
    time: str

    def __post_init__(self) -> None:
        for value, table, dim in ((self.mass, MASS_UNITS, "mass"),
                                  (self.length, LENGTH_UNITS, "length"),
                                  (self.time, TIME_UNITS, "time")):
            if value not in table:
                raise ValueError(f"unsupported {dim} unit {value!r}; known: {sorted(table)}")

    @property
    def label(self) -> str:
        return f"{self.mass}-{self.length}-{self.time}"

    @classmethod
    def from_label(cls, label: str) -> "UnitSystem":
        mass, length, time = label.split("-")
        return cls(mass, length, time)

    def to_si(self, quantity: Quantity) -> float:
        """Multiply a value in this system by this factor to get SI."""
        if quantity not in DIMENSIONS:
            raise ValueError(f"cannot convert quantity {quantity.value!r}: dimensions unknown")
        m, l, t = DIMENSIONS[quantity]
        return MASS_UNITS[self.mass] ** m * LENGTH_UNITS[self.length] ** l * TIME_UNITS[self.time] ** t

    def factor_to(self, quantity: Quantity, other: "UnitSystem") -> float:
        """Multiply a value in this system by this factor to express it in `other`."""
        return self.to_si(quantity) / other.to_si(quantity)


SI = UnitSystem("kg", "m", "s")
KG_MM_MS = UnitSystem("kg", "mm", "ms")