"""
The number that decides which epoch's weights are kept: the mean of two AUCs.

The expression is copied word for word from the 2024 fine-tuning code:
`provenance/gray_zone_20261112/utils.py`, lines 145-149 (the `custom_cervix`
metric for a classification model with more than one output).
`tests/test_finetune_core_matches_gray_zone.py` compares the lines.

It is the mean of (a) the AUC of the first class's score for telling the first
class from the rest, and (b) the AUC of the last class's score for telling the
last class from the rest.

One thing differs from 2024, and it is in what the CALLER passes in, not in the
lines below: 2024 passed the network's raw outputs as `y_pred`; the redo passes
softmax probabilities (Chris, 2026-11-13; DIFF_VS_GRAY_ZONE.md, change C4).
"""

import torch
from monai.metrics import compute_roc_auc
from sklearn.preprocessing import label_binarize


def custom_cervix_metric(y_pred, y_true, n_class):
    """Mean of the first-class-against-rest AUC and the last-class-against-rest AUC.

    y_pred: array of shape (cases, classes), one score per class.
    y_true: array of shape (cases,), the true class of each case as an integer.
    """
    # gray_zone/utils.py lines 145-149, word for word
    metric_value = (compute_roc_auc(torch.tensor(y_pred[:, 0]),
                                    torch.tensor(label_binarize(y_true, classes=list(range(n_class)))[:, 0])) +
                    compute_roc_auc(torch.tensor(y_pred[:, -1]),
                                    torch.tensor(label_binarize(y_true, classes=list(range(n_class)))[:,
                                                 -1]))) / 2
    return metric_value
