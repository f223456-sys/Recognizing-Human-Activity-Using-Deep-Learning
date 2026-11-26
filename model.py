"""Task 2: HARNet = manually implemented BiLSTM + temporal attention + linear output."""
import torch
from torch import nn
from layers import RNNCell, LSTMCell, LSTM, BiLSTM, Attention

class HARNet(nn.Module):
    def __init__(self,input_size=9,hidden_size=64,num_classes=6,attention_size=64):
        super().__init__()
        self.bilstm=BiLSTM(input_size,hidden_size)
        self.attention=Attention(2*hidden_size,attention_size)
        self.classifier=nn.Linear(2*hidden_size,num_classes)
        bound=1.0/(hidden_size**0.5)
        with torch.no_grad():
            self.classifier.weight.uniform_(-bound,bound)
            self.classifier.bias.uniform_(-bound,bound)
    def forward(self,x):
        states=self.bilstm(x)
        context,alpha=self.attention(states)
        return self.classifier(context),alpha

def count_parameters(model): return sum(p.numel() for p in model.parameters() if p.requires_grad)

def parameter_count_hand(hidden=64,input_size=9,num_classes=6,attention_size=64):
    # One LSTM direction: 4H(D+H)+4H; two directions; attention; output classifier.
    one=4*hidden*(input_size+hidden)+4*hidden
    bilstm=2*one
    n_attention=attention_size*(2*hidden)+attention_size+attention_size
    classifier=(2*hidden)*num_classes+num_classes
    total=bilstm+n_attention+classifier
    return f"One LSTM direction: 4 x {hidden} x ({input_size} + {hidden}) + 4 x {hidden} = {one:,}\nBiLSTM: 2 x {one:,} = {bilstm:,}\nAttention: {attention_size} x {2*hidden} + {attention_size} + {attention_size} = {n_attention:,}\nClassifier: {2*hidden} x {num_classes} + {num_classes} = {classifier:,}\nTotal = {bilstm:,} + {n_attention:,} + {classifier:,} = {total:,}",total

if __name__=="__main__":
    torch.manual_seed(0); model=HARNet(); calc,total=parameter_count_hand(); print(calc); print("Count from model:",count_parameters(model)); assert total==count_parameters(model)==46982
    x=torch.zeros(2,128,9); logits,alpha=model(x); print("logits:",logits.shape,"attention:",alpha.shape); assert logits.shape==(2,6) and alpha.shape==(2,128)
    assert RNNCell(9,64)(x[:,0,:],torch.zeros(2,64)).shape==(2,64)
    h0,c0=LSTMCell(9,64)(x[:,0,:],torch.zeros(2,64),torch.zeros(2,64)); assert h0.shape==(2,64) and c0.shape==(2,64)
    assert LSTM(9,64)(x).shape==(2,128,64)
    assert BiLSTM(9,64)(x).shape==(2,128,128)
    assert torch.all(alpha>0) and torch.allclose(alpha.sum(dim=1),torch.ones(2),atol=1e-6)
    print("Parameter, recurrent output-shape, and attention checks: OK")
