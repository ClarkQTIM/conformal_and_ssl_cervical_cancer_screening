"""
The names the tables print for the models, and the small pieces of LaTeX that many tables share.
"""

from stage5.formatting import fixed, signed
from stage5.saved_outputs import ARCHITECTURES, ARMS

NAME_OF_ARCHITECTURE = {"densenet121": "DenseNet121", "resnet50": "ResNet50", "efficientnet_v2_s": "EffNetV2S"}
NAME_OF_ARM = {"supervised": "SL", "dino": "SSL"}
# The six models in the order of the paper: each architecture, the supervised arm before the self-supervised one.
MODELS = [(architecture, arm) for architecture in ARCHITECTURES for arm in ARMS]
LETTER_OF_CLASS = {"Normal": "N", "Indeterminate": "I", "Severe": "S"}
MIDRULE, TOPRULE, BOTTOMRULE = r"\midrule", r"\toprule", r"\bottomrule"


def model_name(architecture, arm):
    """For example "DenseNet121 (SL)"."""
    return f"{NAME_OF_ARCHITECTURE[architecture]} ({NAME_OF_ARM[arm]})"


def bold(text):
    return r"\textbf{" + text + "}"


def tabular(column_specification, lines):
    """The lines of a tabular environment around the given lines."""
    return [r"\begin{tabular}{" + column_specification + "}"] + lines + [r"\end{tabular}"]


def group_heading(number_of_columns, text):
    """A line across the whole table that names the rows below it, in italics."""
    return r"\multicolumn{" + str(number_of_columns) + r"}{l}{\textit{" + text + r"}} \\"


def with_interval(value, low, high, decimals):
    """For example "0.898 [0.886, 0.908]", from three saved numbers."""
    return f"{fixed(value, decimals)} [{fixed(low, decimals)}, {fixed(high, decimals)}]"


def difference_cell(row):
    """For example "$+0.004$ [$-0.009$, $0.016$]", from a row whose "difference" is a text with its sign
    ("+0.004") and whose "interval_low" and "interval_high" are texts without a plus sign. Each number is
    put into LaTeX's mathematics mode so that a minus sign is printed as one."""
    return f"${row['difference']}$ [${row['interval_low']}$, ${row['interval_high']}$]"


def signed_in_text(text, decimals):
    """For example "$-$0.119" and "$+$0.31": only the sign is in mathematics mode."""
    with_sign = signed(text, decimals)
    return f"${with_sign[0]}${with_sign[1:]}"


def set_in_tex(class_names):
    """The set of these classes by their letters, for example "\\{N, I\\}"; the empty set is "\\{\\}"."""
    return r"\{" + ", ".join(LETTER_OF_CLASS[name] for name in class_names) + r"\}"


def set_in_the_files(class_names):
    """The same set as it is written in additions.csv, for example "{Normal, Indeterminate}"."""
    return "{" + ", ".join(class_names) + "}"




def p_value_in_tex(printed_p_value):
    """A printed p-value as a table cell: "<0.001" is put into mathematics mode, for the sign."""
    return f"${printed_p_value}$" if printed_p_value.startswith("<") else printed_p_value
