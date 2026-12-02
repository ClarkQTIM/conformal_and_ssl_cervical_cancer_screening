"""
Check how a saved number becomes the text printed in a table (stage5/formatting.py).

Every expected text below can be checked by eye from the number given.
"""

import pytest

from stage5.formatting import complement, fixed, lowest_and_highest, p_value, plain, signed, whole


def test_a_number_is_rounded_to_the_decimals_asked_for():
    assert fixed("0.8984675496897436", 3) == "0.898"
    assert fixed("0.9546460176991151", 2) == "0.95"
    assert fixed("2", 2) == "2.00"


def test_a_number_ending_in_five_is_rounded_away_from_zero():
    # 5 of 16 is exactly 0.3125. The rule of the tables is the one a reader applies: half goes up.
    assert fixed("0.3125", 3) == "0.313"
    assert fixed("0.125", 2) == "0.13"
    assert fixed("-0.125", 2) == "-0.13"
    assert whole("376.5") == "377"
    assert whole("12.5") == "13"


def test_rounding_goes_by_the_digits_in_the_file_and_only_once():
    # 0.9549 is 0.95 with two decimals. Rounding it first to 0.955 and then to 0.96 would be wrong.
    assert fixed("0.9549", 2) == "0.95"
    # 2.675 is written so in the file, so it is rounded as 2.675 (the computer's nearest binary number is a hair below).
    assert fixed("2.675", 2) == "2.68"


def test_a_value_that_rounds_to_zero_has_no_sign_unless_the_sign_is_asked_for():
    assert fixed("-0.0004", 3) == "0.000"
    assert signed("-0.004", 2) == "-0.00"
    assert signed("0.004", 2) == "+0.00"
    assert plain("-0.004", 2) == "-0.00"


def test_signed_and_plain_differ_only_in_the_plus_sign():
    assert signed("0.0043", 3) == "+0.004"
    assert signed("-0.0091", 3) == "-0.009"
    assert plain("0.0161", 3) == "0.016"
    assert plain("-0.0091", 3) == "-0.009"


def test_counts_are_whole_numbers_with_a_comma_between_thousands():
    assert whole("1686") == "1,686"
    assert whole("803.3") == "803"
    assert whole("938") == "938"


def test_p_values_have_three_decimals_and_the_smallest_are_given_as_below_one_in_a_thousand():
    assert p_value("0.572") == "0.572"
    assert p_value("0.0036") == "0.004"
    assert p_value("0.0006") == "0.001"
    assert p_value("0.0002") == "<0.001"
    assert p_value("1.0") == "1.000"


def test_lowest_and_highest_go_by_the_saved_numbers_not_by_their_texts():
    lowest, highest = lowest_and_highest(["0.278", "0.059", "0.1"], lambda text: fixed(text, 3))
    assert (lowest, highest) == ("0.059", "0.278")
    # As texts "-0.047" would sort before "-0.119"; as numbers -0.119 is the lowest.
    lowest, highest = lowest_and_highest(["-0.047", "-0.119"], lambda text: signed(text, 3))
    assert (lowest, highest) == ("-0.119", "-0.047")


def test_complement_is_one_minus_the_share_with_all_digits():
    assert complement("0.8984") == "0.1016"
    assert fixed(complement("0.8984675496897436"), 3) == "0.102"


@pytest.mark.parametrize("text", ["", "nan", "inf", "-", "abc"])
def test_a_number_that_does_not_exist_is_never_printed(text):
    with pytest.raises(ValueError):
        fixed(text, 3)
    with pytest.raises(ValueError):
        whole(text)
