"""
ResNet50 Alzheimer's Disease Classifier

L-001 fix: Added comprehensive docstrings

This module implements a transfer learning approach using pretrained ResNet50
for Alzheimer's disease detection from brain MRI images.

Classes:
    AlzheimerClassifier: Main classifier using ResNet50 backbone with custom head.
"""

import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import ResNet50_Weights


class AlzheimerClassifier(nn.Module):
    """
    Alzheimer's Disease Classifier using ResNet50 backbone.

    Attributes:
        backbone (nn.Module): ResNet50 model with modified classification head.
        num_classes (int): Number of output classes (default: 4 for dementia stages).

    The classifier replaces the original ResNet50 fully connected layer with:
        - Linear(2048, 512) + BatchNorm + ReLU + Dropout(0.5)
        - Linear(512, 256) + BatchNorm + ReLU + Dropout(0.3)
        - Linear(256, num_classes)
    """

    def __init__(self, num_classes: int = 4, pretrained: bool = True):
        """
        Initialize the Alzheimer classifier.

        Args:
            num_classes (int): Number of output classes. Default is 4:
                - NonDemented
                - VeryMildDemented
                - MildDemented
                - ModerateDemented
            pretrained (bool): Whether to use ImageNet pretrained weights.
                Default is True for better convergence.
        """
        super(AlzheimerClassifier, self).__init__()

        # Load pretrained ResNet50 backbone
        weights = ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = models.resnet50(weights=weights)
        num_features = self.backbone.fc.in_features

        # Custom classification head for Alzheimer's detection
        self.backbone.fc = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.5),

            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(256, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, 3, 224, 224).
                Images should be normalized with ImageNet mean and std.

        Returns:
            torch.Tensor: Logits tensor of shape (batch_size, num_classes).
                Apply softmax to get class probabilities.
        """
        return self.backbone(x)