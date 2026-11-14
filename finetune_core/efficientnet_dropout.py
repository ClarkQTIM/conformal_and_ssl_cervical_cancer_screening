"""
Put dropout layers into torchvision's EfficientNetV2-S, for Monte Carlo dropout.

Why this file exists: torchvision's EfficientNetV2-S has no dropout inside its
blocks. The 2024 fine-tuning code added one dropout layer per block, after the
block's last convolution and its batch norm. The two functions below are copied
from that code: `provenance/gray_zone_20261112/models/model.py`, lines 127-155
(`add_dropout2d_to_efficientnet_second_attempt`) and 157-164 (`set_dropout_rate`).

Change C1, the only change (DIFF_VS_GRAY_ZONE.md):
  * `nn.Dropout` became `nn.Dropout2d`, in both places. Chris decided on
    2026-11-13 that EfficientNetV2-S gets the same kind of dropout as the other
    two architectures: the kind that zeroes whole feature maps. The 2024
    function's own comment already said "Dropout2d".
  * The bare `try`/`except` became an explicit test. 2024 relied on an error to
    skip the two blocks that have a single convolution (the first two blocks of
    the network), and would have hidden any other error too.

`set_dropout_rate` is unchanged. In 2024 it was called right after the insertion;
it also sets the classifier's own, ordinary dropout layer to the same rate.

`tests/test_finetune_core_matches_gray_zone.py` applies C1 to the 2024 text and
requires the result to equal the functions below, and checks that the layers end
up in the same 38 places as with the 2024 function.
"""

import torch.nn as nn
from torchvision.models.efficientnet import FusedMBConv, MBConv


def add_dropout2d_to_efficientnet_second_attempt(model, dropout):

    for module in model.features:  # Accessing the second item in Sequential (index 1)
        if isinstance(module, nn.Sequential):  # Check if the module is FusedMBConv
            for sub_name, sub_module in module.named_children():
                if isinstance(sub_module, FusedMBConv):
                    # Change C1 (see the top of this file): 2024 wrapped the next lines in a bare `try`/`except`,
                    # which silently skipped the blocks that have a single convolution. They are skipped openly here.
                    if len(sub_module.block) < 2:
                        continue
                    # Create a new Sequential with Dropout2d added
                    new_block = nn.Sequential(
                        sub_module.block[1][0],  # Conv2d
                        sub_module.block[1][1],  # BatchNorm2d
                        nn.Dropout2d(p=dropout))   # Dropout

                    # Set the new block back to the original module
                    sub_module.block[1] = new_block

                elif isinstance(sub_module, MBConv):
                    new_block = nn.Sequential(
                            sub_module.block[3][0],  # Conv2d
                            sub_module.block[3][1],  # BatchNorm2d
                            nn.Dropout2d(p=dropout))   # Dropout
                        
                    # Set the new block back to the original module
                    sub_module.block[3] = new_block

    return model


def set_dropout_rate(model, dropout):
    """
    Sets the dropout rate for all Dropout layers
    """
    for m in model.modules():
        if m.__class__.__name__.startswith('Dropout'):
            print(f"Setting dropout rate for {m.__class__.__name__} to {dropout}")
            m.p = dropout
