import torch
import torch.nn as nn
import numpy as np


class DecisionNetwork(nn.Module):

    def __init__(
        self,
        input_size=4,
        output_size=10
    ):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(input_size, 128),
            nn.ReLU(),

            nn.Linear(128, 64),
            nn.ReLU(),

            nn.Linear(64, output_size)
        )

    def forward(self, x):

        return self.network(x)


class DecisionEngine:

    def __init__(
        self,
        input_size=4,
        output_size=10
    ):

        self.model = DecisionNetwork(
            input_size,
            output_size
        )

        self.output_size = output_size

    def predict(self, state):

        features = np.asarray(
            state,
            dtype=np.float32
        )

        if features.shape != (
            self.model.network[0].in_features,
        ):
            raise ValueError("Invalid state dimensions")

        tensor = torch.tensor(
            features,
            dtype=torch.float32
        ).unsqueeze(0)

        self.model.eval()

        with torch.no_grad():

            output = self.model(tensor)

        action = torch.argmax(
            output,
            dim=1
        ).item()

        return action

    def save(self, path):

        torch.save(
            self.model.state_dict(),
            path
        )

    def load(self, path):

        self.model.load_state_dict(
            torch.load(
                path,
                map_location="cpu",
                weights_only=True
            )
        )

        self.model.eval()
