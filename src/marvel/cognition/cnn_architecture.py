"""Small, inspectable eye-state network used for both training and inference."""

from torch import nn


class EyeCNN(nn.Module):
    """Map ``(N, 1, 32, 64)`` grayscale eye crops to one closure logit per eye."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Linear(64, 1)

    def forward(self, x):
        return self.head(self.features(x).flatten(1)).squeeze(1)


class RGBEyeCNN(nn.Module):
    """Keep a spatial grid so the head can distinguish eyelids from eyebrows."""

    def __init__(self):
        super().__init__()
        layers = []
        channels = 3
        for width in (16, 32, 48):
            layers.extend([
                nn.Conv2d(channels, width, 3, padding=1, bias=False),
                nn.BatchNorm2d(width), nn.ReLU(),
                nn.Conv2d(width, width, 3, padding=1, bias=False),
                nn.BatchNorm2d(width), nn.ReLU(), nn.MaxPool2d(2),
            ])
            channels = width
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AvgPool2d(2), nn.Flatten(), nn.Dropout(.3),
                                  nn.Linear(48 * 2 * 4, 1))

    def forward(self, x):
        return self.head(self.features(x)).squeeze(1)
