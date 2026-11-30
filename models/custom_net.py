import torch.nn as nn


class CustomNet(nn.Module):
    def __init__(self, num_classes=200):
        super().__init__()
        # Ogni blocco: Conv (estrae feature) -> ReLU -> MaxPool (dimezza H e W)
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),    # 3x64x64  -> 32x32x32
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 32x32x32 -> 64x16x16
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 64x16x16 -> 128x8x8
            nn.Flatten(),                                                              # -> 128*8*8 = 8192
            nn.Linear(128 * 8 * 8, num_classes),                                       # -> 200 punteggi, uno per classe
        )

    def forward(self, x):
        return self.net(x)
