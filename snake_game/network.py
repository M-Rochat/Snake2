import torch
import torch.nn as nn

class QNetwork(nn.Module):
    """
    Multi-scale CNN Q-network for DQN / Double DQN.

    Same backbone as the old ActorCritic: at each conv level a 5×5 crop
    centred on the snake head is extracted, giving the linear head
    fine-to-coarse spatial context.

        - Raw input crop    →  immediate surroundings  (5×5 cells)
        - After conv1 crop  →  nearby region           (~10×10 cells)
        - After conv2 crop  →  medium range            (~20×20 cells)
        - After conv3 (all) →  global context          (full grid)

    Input:  float32 tensor of shape (B, C, H, W)
    Output: Q-values (B, n_actions)
    """

    CROP = 5

    def __init__(self, in_channels, n_actions, grid_h, grid_w):
        super().__init__()

        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=5, stride=1),
            nn.ReLU(),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=5, stride=2),
            nn.ReLU(),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, stride=2),
            nn.ReLU(),
        )

        k = self.CROP
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, grid_h, grid_w)
            f1 = self.conv1(dummy)
            f2 = self.conv2(f1)
            f3 = self.conv3(f2)
            flat_size = (
                f1.shape[1] * k * k
                + f2.shape[1] * k * k
                + f3.shape[1] * f3.shape[2] * f3.shape[3]
            )

        self.value_stream = nn.Sequential(
            nn.Linear(flat_size, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )
        self.advantage_stream = nn.Sequential(
            nn.Linear(flat_size, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, n_actions),
        )

        self._init_weights()

    @staticmethod
    def _center_crop(x, k):
        _, _, h, w = x.shape
        y0 = (h - k) // 2
        x0 = (w - k) // 2
        return x[:, :, y0:y0 + k, x0:x0 + k]

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_uniform_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def forward(self, x):
        k = self.CROP
        f1 = self.conv1(x)
        f2 = self.conv2(f1)
        f3 = self.conv3(f2)
        features = torch.cat([
            self._center_crop(f1, k).flatten(1),
            self._center_crop(f2, k).flatten(1),
            f3.flatten(1),
        ], dim=1)
        value = self.value_stream(features)
        advantage = self.advantage_stream(features)
        q_values = value + (advantage - advantage.mean(dim=1, keepdim=True))
        return q_values
