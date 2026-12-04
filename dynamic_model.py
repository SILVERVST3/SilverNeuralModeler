"""Stateful, causal single-channel recurrent audio models, 48 kHz."""
from torch import nn

class Dynamics(nn.Module):
    def __init__(self,kind):
        super().__init__()
        if kind not in ('lstm8','gru8'):raise ValueError('Unknown recurrent model.')
        self.rnn=(nn.LSTM if kind=='lstm8' else nn.GRU)(1,8,batch_first=True)
        self.head=nn.Linear(8,1)
    def forward(self,x,state=None):
        y,state=self.rnn(x.unsqueeze(-1),state)
        return self.head(y).squeeze(-1),state
