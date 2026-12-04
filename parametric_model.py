"""Single-control causal neural model. Drive is normalized to [0,1]."""
import torch
from torch import nn

class DriveMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(10,32),nn.Tanh(),nn.Linear(32,1))

    def forward(self,x,drive):
        # drive shape (batch, samples) or (batch,1); one control per output sample.
        windows=x.unfold(-1,9,1)
        control=drive.expand(windows.shape[:2]).unsqueeze(-1)
        return self.net(torch.cat((windows,control),dim=-1)).squeeze(-1)
