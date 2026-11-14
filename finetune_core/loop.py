"""
One training epoch, one validation pass, and the Monte Carlo dropout passes.

The bodies of the three functions are copied from the 2024 fine-tuning code:
  * `train_one_epoch`: `provenance/gray_zone_20261112/train.py`, lines 52-73
  * `validate`:        the same file, lines 78-103
  * `monte_carlo_it`:  `provenance/gray_zone_20261112/evaluate.py`, lines 108-130

Changes (DIFF_VS_GRAY_ZONE.md):
  * C2: the `try`/bare `except` blocks that guessed how to unpack a model's
    output are removed (train.py 63-66 and 94-97; evaluate.py 124-127). The
    three networks of this study return a plain tensor. The function those
    blocks called, `modify_label_outputs_for_model_type`, returns outputs and
    labels unchanged for a classification model with three outputs (a test
    runs the 2024 function to show this), so the call is dropped with them.
  * C5: `tqdm` progress bars are removed; they would fill the log files.
  * C6: in 2024 these lines sat inside one long function. Here each part is its
    own function with a `return`. The scheduler step that followed the
    validation loop (train.py line 104) is made by the caller, with the same
    value.

`tests/test_finetune_core_matches_gray_zone.py` applies exactly these changes to
the 2024 text and requires the result to equal the function bodies below.
"""

import copy

import torch
from monai.transforms import Activations


def train_one_epoch(model, train_loader, loss_function, optimizer, device):
    """Train for one pass over the training data. Returns the mean loss per batch."""
    model.train()
    epoch_loss = 0
    step = 0
    for batch_data in train_loader:
        step += 1

        inputs, labels = batch_data[0].to(device), batch_data[1].to(device)


        optimizer.zero_grad()
        outputs = model(inputs)
        loss = loss_function(outputs, labels)
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()

    epoch_loss /= step
    return epoch_loss


def validate(model, val_loader, loss_function, device):
    """Run the validation data through the model with dropout off.

    Returns (mean loss per batch, the raw outputs of every case, the true class of every case).
    The outputs are raw: no softmax has been applied to them yet.
    """
    model.eval()
    with torch.no_grad():
        y_pred = torch.tensor([], dtype=torch.float32, device=device)
        y = torch.tensor([], dtype=torch.long, device=device)
        val_loss = 0
        step = 0
        for val_data in val_loader:
            step += 1

            val_images, val_labels = (
                    val_data[0].to(device),
                    val_data[1].to(device),
                )

            outputs = model(val_images)


            val_loss += loss_function(outputs, val_labels)
            y_pred = torch.cat([y_pred, outputs], dim=0)
            y = torch.cat([y, val_labels], dim=0)

        avg_val_loss = val_loss / step
    return avg_val_loss, y_pred, y


def monte_carlo_it(model: torch.nn.Module,
                   input_data: torch.Tensor,
                   n_it: int,
                   act: Activations) -> list:
    """ Activate dropout and generate n_it Monte Carlo iterations. """
    model = copy.deepcopy(model)
    input_data = copy.deepcopy(input_data)
    pred_lst = []

    with torch.no_grad():
        # Activate dropout during inference
        for m in model.modules():
            if m.__class__.__name__.startswith('Dropout'):
                m.train()

        for mc_it in range(n_it):
            pred = act(model(input_data))
            pred_lst.append(pred.detach().cpu().numpy().tolist())

    return pred_lst
