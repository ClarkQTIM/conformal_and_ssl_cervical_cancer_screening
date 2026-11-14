"""
Tests of what the copied 2024 pieces compute, on examples small enough to check by hand.

  * the loss (finetune_core/kappa_loss.py)
  * the selection metric (finetune_core/selection_metric.py)
  * one training pass, one validation pass and the Monte Carlo passes (finetune_core/loop.py)
"""

import numpy as np
import pytest
import torch

from finetune_core.kappa_loss import KappaLoss
from finetune_core.loop import monte_carlo_it, train_one_epoch, validate
from finetune_core.selection_metric import custom_cervix_metric


def outputs_whose_softmax_is(probabilities):
    """Network outputs that the softmax turns into exactly these probabilities (each row must sum to 1)."""
    return torch.log(torch.tensor(probabilities, dtype=torch.float32))


# --------------------------------------------------------------------------- the loss

def test_kappa_loss_on_an_example_worked_by_hand():
    """Two cases, three classes.

        case 1: true class 0, predicted probabilities (0.5, 0.3, 0.2)
        case 2: true class 2, predicted probabilities (0.1, 0.2, 0.7)

    W, the weight of each disagreement, is the squared distance between classes:
        [[0, 1, 4], [1, 0, 1], [4, 1, 0]]
    O, true class against predicted probability: row 0 = (0.5, 0.3, 0.2), row 2 = (0.1, 0.2, 0.7).
        sum(W*O) = (1*0.3 + 4*0.2) + (4*0.1 + 1*0.2) = 1.1 + 0.6 = 1.7
    E, what O would be if truth and prediction were unrelated: the cases per class (1, 0, 1)
    times the column sums (0.6, 0.5, 0.9), divided by the number of cases (2):
        row 0 = row 2 = (0.3, 0.25, 0.45)
        sum(W*E) = (1*0.25 + 4*0.45) + (4*0.3 + 1*0.25) = 2.05 + 1.45 = 3.5
    loss = 1.7 / (3.5 + 0.00001)
    """
    outputs = outputs_whose_softmax_is([[0.5, 0.3, 0.2], [0.1, 0.2, 0.7]])
    labels = torch.tensor([0, 2])
    loss = KappaLoss(n_classes=3)(outputs, labels)
    assert float(loss) == pytest.approx(1.7 / (3.5 + 1e-5), rel=1e-5)


def test_kappa_loss_is_zero_for_perfect_predictions():
    outputs = torch.tensor([[50.0, 0.0, 0.0], [0.0, 50.0, 0.0], [0.0, 0.0, 50.0]])
    labels = torch.tensor([0, 1, 2])
    assert float(KappaLoss(n_classes=3)(outputs, labels)) == pytest.approx(0.0, abs=1e-6)


def test_kappa_loss_is_one_when_every_case_gets_the_same_prediction():
    """Then O equals E, so the loss is S / (S + 0.00001) with S = sum(W*O) = 4, whatever the true classes."""
    outputs = outputs_whose_softmax_is([[1 / 3, 1 / 3, 1 / 3]] * 3)
    labels = torch.tensor([0, 1, 2])
    assert float(KappaLoss(n_classes=3)(outputs, labels)) == pytest.approx(4 / (4 + 1e-5), rel=1e-5)


def test_kappa_loss_is_two_when_the_outer_classes_are_swapped():
    """True 0 predicted as 2 and true 2 predicted as 0, with certainty: sum(W*O) = 8 and sum(W*E) = 4."""
    outputs = torch.tensor([[0.0, 0.0, 50.0], [50.0, 0.0, 0.0]])
    labels = torch.tensor([0, 2])
    assert float(KappaLoss(n_classes=3)(outputs, labels)) == pytest.approx(8 / (4 + 1e-5), rel=1e-5)


# --------------------------------------------------------------------------- the selection metric

def test_selection_metric_on_an_example_worked_by_hand():
    """Six cases, two of each class.

    Score of the first class: class-0 cases have 0.9 and 0.4; the others have 0.5, 0.2, 0.1, 0.3.
        0.9 is above all four, 0.4 is above three of the four: 7 of 8 pairs are in the right order. AUC = 0.875
    Score of the last class: class-2 cases have 0.6 and 0.4; the others have 0.05, 0.45, 0.2, 0.5.
        0.6 is above all four, 0.4 is above two of the four: 6 of 8 pairs. AUC = 0.75
    The metric is the mean: 0.8125
    """
    y_true = np.array([0, 0, 1, 1, 2, 2])
    y_pred = np.array([
        [0.90, 0.05, 0.05],
        [0.40, 0.15, 0.45],
        [0.50, 0.30, 0.20],
        [0.20, 0.30, 0.50],
        [0.10, 0.30, 0.60],
        [0.30, 0.30, 0.40],
    ])
    assert custom_cervix_metric(y_pred, y_true, 3) == pytest.approx(0.8125)

    # The score of the middle class plays no part: any other middle column gives the same number.
    y_pred_with_another_middle_column = y_pred.copy()
    y_pred_with_another_middle_column[:, 1] = [9.0, -3.0, 0.0, 7.0, 1.0, 2.0]
    assert custom_cervix_metric(y_pred_with_another_middle_column, y_true, 3) == pytest.approx(0.8125)


def test_selection_metric_differs_between_raw_outputs_and_probabilities():
    """Why change C4 matters. Three cases with these raw outputs:

        case A, class 0: (5, 4, 0)     probability of class 0 = e^5 / (e^5 + e^4 + 1) = 0.727
        case B, class 1: (2, -3, -3)   probability of class 0 = e^2 / (e^2 + 2 e^-3)  = 0.987
        case C, class 2: (0, 0, 9)     probability of class 0 is about 0.0001

    On raw outputs, A has the highest first-class score (5 against 2 and 0): first AUC = 1.
    On probabilities, B is above A (0.987 against 0.727): first AUC = 0.5.
    The last-class AUC is 1 either way. So 2024's metric would be 1.0 and the redo's is 0.75.
    """
    raw_outputs = torch.tensor([[5.0, 4.0, 0.0], [2.0, -3.0, -3.0], [0.0, 0.0, 9.0]])
    y_true = np.array([0, 1, 2])
    probabilities = torch.nn.Softmax(dim=1)(raw_outputs)
    assert float(probabilities[0, 0]) == pytest.approx(0.727, abs=0.001)
    assert float(probabilities[1, 0]) == pytest.approx(0.987, abs=0.001)

    assert custom_cervix_metric(raw_outputs.numpy(), y_true, 3) == pytest.approx(1.0)
    assert custom_cervix_metric(probabilities.numpy(), y_true, 3) == pytest.approx(0.75)


# --------------------------------------------------------------------------- the passes

class LossThatRemembersItsValues:
    """The loss, wrapped so that a test can see the value of every batch."""

    def __init__(self):
        self.loss = KappaLoss(n_classes=3)
        self.values = []

    def __call__(self, outputs, labels):
        value = self.loss(outputs, labels)
        self.values.append(float(value))
        return value


def two_small_batches():
    torch.manual_seed(0)
    first_batch = (torch.randn(4, 5), torch.tensor([0, 1, 2, 1]))
    second_batch = (torch.randn(3, 5), torch.tensor([2, 0, 1]))
    return [first_batch, second_batch]


def test_train_one_epoch_returns_the_mean_batch_loss_and_changes_the_weights():
    torch.manual_seed(1)
    model = torch.nn.Linear(5, 3)
    weights_before = model.weight.detach().clone()
    optimizer = torch.optim.Adam(model.parameters(), 1e-2)
    loss_function = LossThatRemembersItsValues()

    epoch_loss = train_one_epoch(model, two_small_batches(), loss_function, optimizer, "cpu")

    assert len(loss_function.values) == 2
    assert epoch_loss == pytest.approx(sum(loss_function.values) / 2)
    assert not torch.equal(model.weight.detach(), weights_before)
    assert model.training


def test_validate_returns_raw_outputs_in_order_and_leaves_the_weights_alone():
    torch.manual_seed(1)
    model = torch.nn.Linear(5, 3)
    weights_before = model.weight.detach().clone()
    batches = two_small_batches()
    loss_function = LossThatRemembersItsValues()

    avg_val_loss, y_pred, y = validate(model, batches, loss_function, "cpu")

    assert float(avg_val_loss) == pytest.approx(sum(loss_function.values) / 2)
    with torch.no_grad():
        expected_outputs = torch.cat([model(batches[0][0]), model(batches[1][0])])
    assert torch.equal(y_pred, expected_outputs)                 # raw outputs: no softmax was applied
    assert not torch.allclose(y_pred.sum(dim=1), torch.ones(7))  # ... so the rows do not sum to 1
    assert y.tolist() == [0, 1, 2, 1, 2, 0, 1]
    assert torch.equal(model.weight.detach(), weights_before)
    assert not model.training


def test_monte_carlo_passes_switch_dropout_on_in_a_copy_only():
    torch.manual_seed(2)
    model = torch.nn.Sequential(torch.nn.Linear(5, 50), torch.nn.Dropout(p=0.5), torch.nn.Linear(50, 3))
    model.eval()
    input_data = torch.randn(4, 5)
    act = torch.nn.Softmax(dim=1)
    with torch.no_grad():
        plain_pass = act(model(input_data))

    passes = monte_carlo_it(model, input_data, 6, act)

    assert len(passes) == 6                                    # one entry per pass
    assert np.array(passes).shape == (6, 4, 3)                 # passes x cases x classes
    assert np.allclose(np.array(passes).sum(axis=2), 1.0)      # every pass gives probabilities
    assert not np.allclose(passes[0], passes[1])               # dropout was on: the passes differ
    assert not np.allclose(passes[0], plain_pass.numpy())
    assert not model[1].training                               # the model that was handed in is untouched
    with torch.no_grad():
        assert torch.equal(act(model(input_data)), plain_pass)
