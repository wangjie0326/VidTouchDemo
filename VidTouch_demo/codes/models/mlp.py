import torch.nn as nn

class MLP(nn.Module):
    def __init__(self, input_dim=256, hidden_dim=512,
                 num_weave_classes=5,
                 num_material_classes=5,
                 num_use_classes=5,
                 num_feature_classes=10):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        self.head_weave = nn.Linear(hidden_dim, num_weave_classes)
        self.head_material = nn.Linear(hidden_dim, num_material_classes)
        self.head_use = nn.Linear(hidden_dim, num_use_classes)
        self.head_feature = nn.Linear(hidden_dim, num_feature_classes)

    def forward(self, x):
        x = self.shared(x)
        return {
            'weave': self.head_weave(x),
            'material': self.head_material(x),
            'use': self.head_use(x),
            'feature': self.head_feature(x)
        }