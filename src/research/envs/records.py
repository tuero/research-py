"""Field parsing shared by the puzzle record formats."""


def unsigned(field: str, label: str) -> int:
    """Parse one nonnegative integer field as the C++ loaders do (ASCII digits, fits an int32)."""
    digits = field.lstrip("0") or "0"
    if not field.isascii() or not field.isdecimal() or len(digits) > 10:
        raise ValueError(f"invalid {label}: {field!r}")
    value = int(digits)
    if value > 2**31 - 1:
        raise ValueError(f"{label} exceeds supported range")
    return value
