from __future__ import annotations

import pyarrow as pa
import pyarrow.compute as pc

QUANTITY_SCALE = 100_000_000

def quantity_units(values):
    """Sum base quantities at the eight-decimal resolution of the tick input."""
    decimal_values = pc.cast(pa.array(values), pa.decimal128(38, 8))
    amount = pc.sum(decimal_values).as_py()
    if amount is None:
        return 0
    numerator, denominator = amount.as_integer_ratio()
    units, remainder = divmod(numerator * QUANTITY_SCALE, denominator)
    if remainder:
        raise ArithmeticError("Quantity sum fell outside the eight-decimal source lattice")
    return units

