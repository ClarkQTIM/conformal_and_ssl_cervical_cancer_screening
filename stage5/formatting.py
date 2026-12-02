"""
How a number from a saved file becomes the text printed in a table.

Why this file exists
--------------------
Every table of the paper shows numbers that were computed by stage 4 and saved with all their
digits. Between the saved file and the table there is one step only, rounding, and it is done
here, in one place, so that the same number is rounded the same way wherever it is printed.

How numbers are rounded
-----------------------
From the digits written in the saved file, half away from zero: 0.8065 becomes 0.807 and 12.5
becomes 13. This is the rule a reader applies by eye. It is done on the decimal text of the file,
not on the binary number in the computer's memory, so a value that the file shows as 0.125 is
rounded as 0.125 and not as the slightly different binary number nearest to it.

A number that does not exist (an empty field, "nan", an infinite value) is never printed as a
dash or a zero here: these functions stop. A table that has a cell for a number that may not
exist says so in its own code.
"""

import decimal

MINUS_SIGN = "-"


def as_decimal(text, what="a number"):
    """The number written in a field of a saved file, exactly as written. Stops if there is no finite number."""
    if text is None or text.strip() == "":
        raise ValueError(f"{what}: the field is empty")
    try:
        number = decimal.Decimal(text.strip())
    except decimal.InvalidOperation:
        raise ValueError(f"{what}: {text!r} is not a number") from None
    if not number.is_finite():
        raise ValueError(f"{what}: {text!r} is not a finite number")
    return number


def fixed(text, decimals):
    """For example fixed("0.8065", 3) is "0.807". A value that rounds to zero is printed without a sign."""
    number = as_decimal(text)
    step = decimal.Decimal(1).scaleb(-decimals)
    rounded_number = number.quantize(step, rounding=decimal.ROUND_HALF_UP)
    if rounded_number == 0:
        rounded_number = abs(rounded_number)
    return f"{rounded_number:.{decimals}f}"


def signed(text, decimals):
    """As `fixed`, with the sign always shown: "+0.004", "-0.009". A value that rounds to zero keeps the
    sign of the unrounded value ("-0.00" for -0.004), so that the direction of a difference is not lost."""
    number = as_decimal(text)
    step = decimal.Decimal(1).scaleb(-decimals)
    magnitude = abs(number).quantize(step, rounding=decimal.ROUND_HALF_UP)
    sign = MINUS_SIGN if number < 0 else "+"
    return f"{sign}{magnitude:.{decimals}f}"


def plain(text, decimals):
    """As `signed`, but a plus sign is not written: "0.016", "-0.009", and "-0.00" for -0.004.
    Used for the two ends of an interval around a difference."""
    with_sign = signed(text, decimals)
    return with_sign[1:] if with_sign.startswith("+") else with_sign


def whole(text):
    """A count as a whole number with a comma between thousands: "1,686". A mean count over the splits
    (803.3) is rounded to the nearest whole number."""
    return f"{int(as_decimal(text).quantize(decimal.Decimal(1), rounding=decimal.ROUND_HALF_UP)):,}"


def p_value(text):
    """A p-value with three decimals; one that would be printed as 0.000 is printed as "<0.001"."""
    as_printed = fixed(text, 3)
    return "<0.001" if as_printed == "0.000" else as_printed


def lowest_and_highest(texts, format_one):
    """The lowest and the highest of several saved numbers, each formatted with `format_one`.
    Returns the two texts; they are equal when every number is printed the same."""
    if len(texts) == 0:
        raise ValueError("lowest_and_highest: no numbers given")
    numbers = sorted(texts, key=as_decimal)
    return format_one(numbers[0]), format_one(numbers[-1])


def complement(text):
    """One minus a share, as text with all digits. The share of images whose set does NOT contain the
    true class is one minus the coverage; the saved files hold the coverage."""
    return str(1 - as_decimal(text))
