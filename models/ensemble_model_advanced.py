"""
Ensemble Model - Combines 3 Different Architectures
ResNet50 + EfficientNet-B0 + DenseNet121
"""

import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import ResNet50_Weights, EfficientNet_B0_Weights, DenseNet121_Weights

class EnsembleModel(nn.Module):
    """
    Ensemble of 3 different architectures
    - ResNet50
    - EfficientNet-B0  
    - DenseNet121
    """
    
    def __init__(self, num_classes=4, pretrained=True):
        """Build the three-model ensemble.

        Args:
            num_classes: Number of output classes.
            pretrained: If True (default), load ImageNet weights for each
                backbone.  Pass False when you are about to load a full
                checkpoint — it avoids a redundant ~300 MB download.
        """
        super(EnsembleModel, self).__init__()

        _rn_w  = ResNet50_Weights.IMAGENET1K_V1      if pretrained else None
        _eff_w = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        _dn_w  = DenseNet121_Weights.IMAGENET1K_V1   if pretrained else None

        # Model 1: ResNet50
        self.resnet50 = models.resnet50(weights=_rn_w)
        num_features_resnet = self.resnet50.fc.in_features
        self.resnet50.fc = nn.Sequential(
            nn.Linear(num_features_resnet, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),  # H-007 fix: Standardized dropout
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),  # H-007 fix: Standardized dropout
            nn.Linear(256, num_classes)
        )

        # Model 2: EfficientNet-B0
        self.efficientnet = models.efficientnet_b0(weights=_eff_w)
        num_features_eff = self.efficientnet.classifier[1].in_features
        self.efficientnet.classifier = nn.Sequential(
            nn.Dropout(0.3),  # H-007 fix: Standardized dropout
            nn.Linear(num_features_eff, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),  # H-007 fix: Standardized dropout
            nn.Linear(512, num_classes)
        )

        # Model 3: DenseNet121
        self.densenet = models.densenet121(weights=_dn_w)
        num_features_dense = self.densenet.classifier.in_features
        self.densenet.classifier = nn.Sequential(
            nn.Linear(num_features_dense, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),  # H-007 fix: Standardized dropout
            nn.Linear(512, num_classes)
        )
        
        # Ensemble weights (learnable) - H-004 fix: softmax ensures positive weights summing to 1
        self.weights = nn.Parameter(torch.ones(3) / 3)

        # H-007 fix: Standardized dropout rates across models for consistency
        # All models now use dropout=0.3 for final layer for fair comparison

    def forward(self, x):
        """
        Forward pass through all 3 models and combine.
        Uses softmax-normalized weights to ensure stable ensemble (H-004 fix).
        """
        # Get predictions from each model
        out1 = self.resnet50(x)
        out2 = self.efficientnet(x)
        out3 = self.densenet(x)

        # Normalize weights with softmax to ensure positive and sum to 1 (H-004 fix)
        w = torch.softmax(self.weights, dim=0)

        # Weighted average
        output = w[0] * out1 + w[1] * out2 + w[2] * out3

        return output
    
    def get_individual_predictions(self, x):
        """
        Get predictions from each model separately
        """
        with torch.no_grad():
            out1 = self.resnet50(x)
            out2 = self.efficientnet(x)
            out3 = self.densenet(x)
        
        return out1, out2, out3
