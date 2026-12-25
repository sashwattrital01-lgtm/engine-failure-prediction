from torch import nn


class Life(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.lstm = nn.LSTM(n, 40, batch_first=True)
        self.head = nn.Linear(40, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1]).flatten() * 50 + 65
