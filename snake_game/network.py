import torch
import torch.nn as nn
import numpy as np


class ActorCritic(nn.Module):
    """
    Multi-scale CNN with separate actor (policy) and critic (value) heads.

    At each conv level a 5×5 crop centred on the snake head is extracted,
    giving the linear layers fine-to-coarse spatial context:
        - Raw input crop    →  immediate surroundings  (5×5 cells)
        - After conv1 crop  →  nearby region           (~10×10 cells)
        - After conv2 crop  →  medium range             (~20×20 cells)
        - After conv3 (all) →  global context           (full grid)

    Input:  float32 tensor of shape (B, C, H, W)
    Output: action logits (B, n_actions), state value (B, 1)
    """

    CROP = 5  # crop size at each level (except last which is flattened fully)

    def __init__(self, in_channels, n_actions, grid_h, grid_w):
        super().__init__()

        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
        )

        # Compute flattened size from the multi-scale crops
        k = self.CROP
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, grid_h, grid_w)
            f1 = self.conv1(dummy)
            f2 = self.conv2(f1)
            f3 = self.conv3(f2)
            flat_size = (
                in_channels * k * k
                + f1.shape[1] * k * k
                + f2.shape[1] * k * k
                + f3.shape[1] * f3.shape[2] * f3.shape[3]
            )


        self.actor = nn.Sequential(
            nn.Linear(flat_size, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, n_actions),
        )

        self.critic = nn.Sequential(
            nn.Linear(flat_size, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )

        self._init_weights()

    @staticmethod
    def _center_crop(x, k):
        """Crop a k×k patch from the spatial centre of x."""
        _, _, h, w = x.shape
        y0 = (h - k) // 2
        x0 = (w - k) // 2
        return x[:, :, y0:y0 + k, x0:x0 + k]

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.zeros_(m.bias)
        # Smaller init for policy output
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.01)
        nn.init.orthogonal_(self.critic[-1].weight, gain=1.0)

    def forward(self, x):
        """
        x: (B, C, H, W) observation tensor
        """
        k = self.CROP
        crops = [self._center_crop(x, k).flatten(start_dim=1)]

        f1 = self.conv1(x)
        crops.append(self._center_crop(f1, k).flatten(start_dim=1))

        f2 = self.conv2(f1)
        crops.append(self._center_crop(f2, k).flatten(start_dim=1))

        f3 = self.conv3(f2)
        crops.append(f3.flatten(start_dim=1))  # small enough to keep all

        features = torch.cat(crops, dim=1)
        logits = self.actor(features)
        value = self.critic(features.detach())
        return logits, value
