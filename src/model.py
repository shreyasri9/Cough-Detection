import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

class AudioResNet(nn.Module):
    def __init__(self, num_classes=8):
        super().__init__()

        # Load pretrained ResNet18
        backbone = resnet18(weights=ResNet18_Weights.DEFAULT)

        # Change first conv layer to accept 1 channel
        backbone.conv1 = nn.Conv2d(
            1, 64, kernel_size=7, stride=2, padding=3, bias=False
        )

        # Replace classification head
        backbone.fc = nn.Linear(512, num_classes)

        self.model = backbone

    def forward(self, x):
        return self.model(x)
