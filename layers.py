"""Manually implemented recurrent cells/layers and temporal attention (no torch built-ins)."""
import math
import torch
from torch import nn

class RNNCell(nn.Module):
    def __init__(self, input_size=9, hidden_size=64):
        super().__init__(); self.input_size=input_size; self.hidden_size=hidden_size
        bound=1/math.sqrt(hidden_size)
        self.W=nn.Parameter(torch.empty(hidden_size,input_size).uniform_(-bound,bound))
        self.U=nn.Parameter(torch.empty(hidden_size,hidden_size).uniform_(-bound,bound))
        self.b=nn.Parameter(torch.empty(hidden_size).uniform_(-bound,bound))
    def forward(self,x,h):
        return torch.tanh(x @ self.W.T + h @ self.U.T + self.b)

class LSTMCell(nn.Module):
    def __init__(self,input_size=9,hidden_size=64):
        super().__init__(); self.input_size=input_size; self.hidden_size=hidden_size
        bound=1/math.sqrt(hidden_size)
        self.W=nn.Parameter(torch.empty(4*hidden_size,input_size).uniform_(-bound,bound))
        self.U=nn.Parameter(torch.empty(4*hidden_size,hidden_size).uniform_(-bound,bound))
        self.b=nn.Parameter(torch.empty(4*hidden_size).uniform_(-bound,bound))
    def forward(self,x,h,c):
        x_proj=x @ self.W.T + self.b
        return self.forward_projected(x_proj,h,c)
    def forward_projected(self,x_proj,h,c):
        gates=x_proj + h @ self.U.T
        i,f,g,o=gates.chunk(4,dim=-1)
        i=torch.sigmoid(i); f=torch.sigmoid(f); g=torch.tanh(g); o=torch.sigmoid(o)
        c_new=f*c+i*g
        h_new=o*torch.tanh(c_new)
        return h_new,c_new

class LSTM(nn.Module):
    def __init__(self,input_size=9,hidden_size=64):
        super().__init__(); self.cell=LSTMCell(input_size,hidden_size); self.hidden_size=hidden_size
    def forward(self,x):
        # x: (B,T,D), return every state: (B,T,H)
        B,T,_=x.shape; h=x.new_zeros((B,self.hidden_size)); c=x.new_zeros((B,self.hidden_size)); outputs=[]
        # Input projection is computed for the entire sequence once, not separately at each step.
        x_proj=x @ self.cell.W.T + self.cell.b
        for t in range(T):
            h,c=self.cell.forward_projected(x_proj[:,t,:],h,c); outputs.append(h)
        return torch.stack(outputs,dim=1)

class BiLSTM(nn.Module):
    def __init__(self,input_size=9,hidden_size=64):
        super().__init__(); self.forward_lstm=LSTM(input_size,hidden_size); self.backward_lstm=LSTM(input_size,hidden_size); self.hidden_size=hidden_size
    def forward(self,x):
        forward=self.forward_lstm(x)
        backward_reversed=self.backward_lstm(torch.flip(x,dims=[1]))
        backward=torch.flip(backward_reversed,dims=[1])
        return torch.cat([forward,backward],dim=-1)

class Attention(nn.Module):
    def __init__(self,input_size=128,attention_size=64):
        super().__init__(); bound=1/math.sqrt(attention_size)
        self.Wa=nn.Parameter(torch.empty(attention_size,input_size).uniform_(-bound,bound))
        self.ba=nn.Parameter(torch.empty(attention_size).uniform_(-bound,bound))
        self.v=nn.Parameter(torch.empty(attention_size).uniform_(-bound,bound))
    def forward(self,h):
        # h (B,T,2H); alpha normalized over time; context weighted sum
        e=torch.tanh(h @ self.Wa.T + self.ba) @ self.v
        alpha=torch.softmax(e,dim=1)
        context=torch.sum(alpha.unsqueeze(-1)*h,dim=1)
        return context,alpha
