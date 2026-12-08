"""
Step 3 of the project: the CNN decoder.

Input:  alarm images, shape (batch, frames, side, side)
        distance 3 -> (batch, 4, 4, 4), distance 5 -> (batch, 6, 6, 6), distance 7 -> (batch, 8, 8, 8)
Output: one number per sample (a "logit"). Positive = probably flipped, negative = probably not.

Use:    from model import CNNDecoder
        model = CNNDecoder(frames=4, side=4, conv_layers=3)

The number of conv layers can also be set with the CONV_LAYERS environment variable
(read by 04_train.py and by the self-test below), e.g.  CONV_LAYERS=5 python model.py
"""

import os

import torch
import torch.nn as nn


class CNNDecoder(nn.Module):
    def __init__(self, frames, side, filters=64, conv_layers=3):
        super().__init__()
        if conv_layers < 1:
            raise ValueError("conv_layers must be at least 1")

        # Part 1: convolution layers - spot local alarm patterns
        # padding=1 keeps the image size the same, so edge checks are not lost
        layers = [nn.Conv2d(frames, filters, kernel_size=3, padding=1), nn.ReLU()]
        for _ in range(conv_layers - 1):
            layers += [nn.Conv2d(filters, filters, kernel_size=3, padding=1), nn.ReLU()]
        self.conv = nn.Sequential(*layers)

        # Part 2: dense layers - combine all findings into one answer
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(filters * side * side, 128), nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        return self.head(self.conv(x)).squeeze(1)


if __name__ == "__main__":
    # quick self-test: run a fake batch through the model and print the shapes
    conv_layers = int(os.environ.get("CONV_LAYERS", 3))
    model = CNNDecoder(frames=4, side=4, conv_layers=conv_layers)
    print("conv layers ", conv_layers)
    x = torch.zeros(256, 4, 4, 4)
    print("input       ", tuple(x.shape))
    print("after conv  ", tuple(model.conv(x).shape))
    print("output      ", tuple(model(x).shape))
    print("weights     ", sum(p.numel() for p in model.parameters()))
