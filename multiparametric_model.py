"""Short-memory neural model conditioned on 2–4 normalized controls."""
import torch
from torch import nn


class MultiMLP(nn.Module):
    def __init__(self, controls):
        super().__init__()
        if type(controls) is not int or not 2 <= controls <= 4:
            raise ValueError('Expected 2–4 controls.')
        self.controls = controls
        self.net = nn.Sequential(nn.Linear(9+controls,32),nn.Tanh(),nn.Linear(32,1))

    def forward(self,x,control):
        # x: (batch, samples+8); control: (batch,1 or samples,controls)
        windows=x.unfold(-1,9,1)
        if (control.ndim!=3 or control.shape[0]!=x.shape[0] or
            control.shape[2]!=self.controls or control.shape[1] not in (1,windows.shape[1])):
            raise ValueError('Incompatible control tensor.')
        c=control.expand(windows.shape[0],windows.shape[1],self.controls)
        return self.net(torch.cat((windows,c),dim=-1)).squeeze(-1)
