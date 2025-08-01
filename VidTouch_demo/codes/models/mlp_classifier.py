# models/mlp_classifier.py

import torch.nn as nn

class MultiLabelMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim,
                 weave_classes, material_classes, usage_classes, feature_vocab_size):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        self.fc_weave = nn.Linear(hidden_dim, weave_classes)
        self.fc_material = nn.Linear(hidden_dim, material_classes)
        self.fc_usage = nn.Linear(hidden_dim, usage_classes)
        self.fc_features = nn.Linear(hidden_dim, feature_vocab_size)

    def forward(self, x):
        x = self.shared(x)
        return (
            self.fc_weave(x),
            self.fc_material(x),
            self.fc_usage(x),
            self.fc_features(x)
        )