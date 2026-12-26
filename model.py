import torch
import torch.nn as nn


class SnakeCNN(nn.Module):
    def __init__(self, grid_size=15):
        super().__init__()
        self.grid_size = grid_size
        self.feature_count = 17
        self.input_size = self.feature_count + 2 * grid_size**2

        self.cnn = nn.Sequential(
            nn.Conv2d(2, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten()
        )

        reduced_size = (grid_size + 1) // 2
        self.fc = nn.Sequential(
            nn.Linear(32 * reduced_size**2 + self.feature_count, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 3)
        )

    def forward(self, x):
        single = x.ndim == 1
        if single:
            x = x.unsqueeze(0)

        features = x[:, :self.feature_count]
        board = x[:, self.feature_count:].reshape(
            -1, 2, self.grid_size, self.grid_size
        )
        board_features = self.cnn(board)
        q_values = self.fc(torch.cat((features, board_features), dim=1))
        return q_values.squeeze(0) if single else q_values


def build_model(observation_mode="gap27", grid_size=15, architecture="mlp", hidden_size=128):
    if architecture == "cnn":
        if observation_mode != "full_board":
            raise ValueError("CNN requires full_board observations")
        model = SnakeCNN(grid_size)
    else:
        size = {"legacy17":17, "food21":21, "time22":22, "gap27":27, "full_board":17+2*grid_size**2}[observation_mode]
        model = nn.Sequential(nn.Linear(size,hidden_size), nn.ReLU(), nn.Linear(hidden_size,hidden_size), nn.ReLU(), nn.Linear(hidden_size,3))
    model.observation_mode = observation_mode
    model.grid_size = grid_size
    return model


def load_model(path, grid_size=15):
    weights = torch.load(path, map_location="cpu", weights_only=True)
    if "cnn.0.weight" in weights:
        model = build_model("full_board", grid_size, "cnn")
    else:
        size = weights["0.weight"].shape[1]
        modes = {17:"legacy17", 21:"food21", 22:"time22", 27:"gap27", 17+2*grid_size**2:"full_board"}
        if size not in modes:
            raise ValueError(f"Unsupported input dimension: {size}")
        model = build_model(modes[size], grid_size, hidden_size=weights["0.weight"].shape[0])
    model.load_state_dict(weights)
    model.eval()
    return model


def expand_legacy_model(source, observation_mode):
    """Zero new input columns; preserve all learned legacy parameters."""
    if getattr(source, "observation_mode", None) != "legacy17" or observation_mode not in ("food21", "time22"):
        raise ValueError("Transfer requires a legacy17 MLP and food21/time22 target")
    target = build_model(observation_mode, source.grid_size, hidden_size=source[0].out_features)
    weights = source.state_dict()
    new_weights = target.state_dict()
    for key, value in weights.items():
        if key == "0.weight":
            new_weights[key].zero_()
            new_weights[key][:, :17].copy_(value)
        else:
            new_weights[key].copy_(value)
    target.load_state_dict(new_weights)
    return target
