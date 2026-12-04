"""Causal conditioned gain networks for mono dynamics, at 48 kHz."""
import torch
from torch import nn


class AdvancedDynamics(nn.Module):
    def __init__(self,kind,controls):
        super().__init__()
        if kind not in ('multi_lstm8','multi_gru8') or type(controls) is not int or not 2<=controls<=4:
            raise ValueError('Expected multi_lstm8/multi_gru8 and 2–4 controls.')
        self.controls=controls
        self.rnn=(nn.LSTM if kind=='multi_lstm8' else nn.GRU)(2+controls,8,batch_first=True)
        self.head=nn.Linear(8,1)
        # Start close to unity gain, keeping recurrent gradients nonzero.
        with torch.no_grad():
            self.head.weight.mul_(.1)
            self.head.bias.zero_()

    def forward(self,x,control,state=None):
        if (x.ndim!=2 or control.ndim!=3 or control.shape[0]!=x.shape[0]
                or control.shape[1] not in (1,x.shape[1]) or control.shape[2]!=self.controls):
            raise ValueError('Incompatible input/control shape.')
        c=control.expand(x.shape[0],x.shape[1],self.controls)
        z=torch.cat((x.unsqueeze(-1),x.abs().unsqueeze(-1),c),dim=-1)
        h,state=self.rnn(z,state)
        gain=2*torch.sigmoid(self.head(h).squeeze(-1))
        return x*gain,state
