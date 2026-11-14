"""
The loss used for fine-tuning: a quadratic weighted kappa loss.

Copied word for word from the 2024 fine-tuning code:
`provenance/gray_zone_20261112/loss.py`, lines 199-221 (class `KappaLoss`).
Nothing is changed. `tests/test_finetune_core_matches_gray_zone.py` compares the
class below with those lines.

What it computes, for one batch: the network outputs go through a softmax; O is
the table of true class against predicted probability; E is the table expected
if truth and prediction were unrelated; W weights a disagreement by the squared
distance between the classes. The loss is sum(W*O) / sum(W*E). It is 0 for
perfect predictions and about 1 for predictions unrelated to the truth.
"""

import numpy as np
import torch


class KappaLoss():
    def __init__(self, n_classes):
        self.n_classes = n_classes

    def __call__(self, output, y):
        ohe_y = torch.zeros_like(output)
        batch_size = y.size(0)
        for i in range(batch_size):
            ohe_y[i, y[i].long()] = 1.

        output = torch.nn.Softmax(dim=1)(output)
        # print(f'outputs after soft max inside kappa loss: \n{output}') # added 09-24-2022 to test WK with 2-class
        W = np.zeros((self.n_classes, self.n_classes))
        for i in range(self.n_classes):
            for j in range(self.n_classes):
                W[i, j] = abs(i - j) ** 2

        W = torch.from_numpy(W.astype(np.float32)).to(y.device)

        O = torch.matmul(ohe_y.t(), output)
        E = torch.matmul(ohe_y.sum(dim=0).view(-1, 1), output.sum(dim=0).view(1, -1)) / O.sum()

        return (W * O).sum() / ((W * E).sum() + 1e-5)
