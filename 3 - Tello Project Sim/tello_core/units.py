"""Display units for the pilot (all logic stays metric / Celsius)."""
from . import config


def temp(c):
    """'198F' (TEMP_UNIT F) or '92C' from a Celsius reading; '--' if unknown."""
    try:
        c = float(c)
    except (TypeError, ValueError):
        return "--"
    if c != c:
        return "--"
    if getattr(config, "TEMP_UNIT", "F").upper() == "F":
        return f"{c * 9 / 5 + 32:.0f}F"
    return f"{c:.0f}C"
