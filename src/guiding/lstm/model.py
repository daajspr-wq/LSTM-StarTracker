"""model.py - LSTM qui prédit où sera le champ d'étoiles à j + latence + 1 (en pixels normalisés)."""
from torch import nn

from interfaces import INPUT_SIZE, OUTPUT_SIZE


class DriftLSTM(nn.Module):
    """x : (batch, 60, INPUT_SIZE) -> (batch, 2).

    INPUT_SIZE vient de interfaces.py (= len(FEATURES) = 9) : il ne peut plus se
    désynchroniser du générateur. hidden_size=32 par défaut (~6,6k paramètres) : avec 64
    on dépasse le nombre de fenêtres d'entraînement disponibles et ça sur-apprend.
    """

    def __init__(self, input_size=INPUT_SIZE, hidden_size=32, output_size=OUTPUT_SIZE,
                 num_layers=1, dropout=0.0):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers=num_layers, batch_first=True,
                            dropout=dropout if num_layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Linear(hidden_size, 32), nn.ReLU(),
                                  nn.Linear(32, output_size))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])      # on lit 60 s, on ne répond qu'au dernier pas
