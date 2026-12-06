from iotj_paths import REPO_ROOT as _REPO, DATA_ROOT as _DATA
import torch
import torch.nn as nn

class Block(nn.Module):

    def __init__(self, c_in, c_out):
        super().__init__()
        self.f = nn.Sequential(nn.Conv1d(c_in, c_out, 5, padding=2), nn.BatchNorm1d(c_out), nn.ReLU(), nn.Conv1d(c_out, c_out, 5, padding=2), nn.BatchNorm1d(c_out))
        self.skip = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x):
        return torch.relu(self.f(x) + self.skip(x))

class TBResNet1D(nn.Module):

    def __init__(self, num_classes, in_channels=3, width=64):
        super().__init__()
        self.body = nn.Sequential(Block(in_channels, width), Block(width, width), Block(width, width), nn.AdaptiveAvgPool1d(1), nn.Flatten())
        self.fc = nn.Linear(width, num_classes)

    def forward(self, x):
        return self.fc(self.body(x.squeeze(2)))

class BlockBN(nn.Module):

    def __init__(self, c_in, c_out):
        super().__init__()
        self.conv1 = nn.Conv1d(c_in, c_out, 5, padding=2)
        self.bn1 = nn.BatchNorm1d(c_out)
        self.conv2 = nn.Conv1d(c_out, c_out, 5, padding=2)
        self.bn2 = nn.BatchNorm1d(c_out)
        self.skip = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x):
        return torch.relu(self.bn2(self.conv2(torch.relu(self.bn1(self.conv1(x))))) + self.skip(x))

class TBResNet1DBN(TBResNet1D):

    def __init__(self, num_classes, in_channels=3, width=64):
        super().__init__(num_classes, in_channels, width)
        self.body = nn.Sequential(BlockBN(in_channels, width), BlockBN(width, width), BlockBN(width, width), nn.AdaptiveAvgPool1d(1), nn.Flatten())
