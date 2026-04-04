from __future__ import unicode_literals, print_function, division
import unicodedata, re, random, torch, torch.nn as nn
from torch import optim
import torch.nn.functional as F
from sklearn.model_selection import train_test_split

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SOS, EOS, MAX_LEN = 0, 1, 15

class Lang:
    def __init__(self, n):
        self.n, self.w2i, self.i2w, self.nw = n, {}, {0:"SOS",1:"EOS"}, 2
    def add(self, s):
        for w in s.split():
            if w not in self.w2i:
                self.w2i[w], self.i2w[self.nw], self.nw = self.nw, w, self.nw+1

def norm(s):
    s = ''.join(c for c in unicodedata.normalize('NFD',s.lower()) if unicodedata.category(c)!='Mn')
    return re.sub(r"[^a-zA-Z.!?]+", " ", re.sub(r"([.!?])", r" \1", s))

lines = open('data/eng-fra.txt').read().strip().split('\n')
pairs = [[norm(s) for s in l.split('\t')[:2]][::-1] for l in lines]
pref = ("i am","i m","he is","he s","she is","she s","you are","you re","we are","we re","they are","they re")
pairs = [p for p in pairs if len(p[0].split())<MAX_LEN and len(p[1].split())<MAX_LEN and p[1].startswith(pref)]

il, ol = Lang('fr'), Lang('en')
for p in pairs: il.add(p[0]); ol.add(p[1])

X, y = [i[0] for i in pairs], [i[1] for i in pairs]
Xt, Xs, yt, ys = train_test_split(X, y, test_size=0.1, random_state=42)
train_pairs, test_pairs = list(zip(Xt,yt)), list(zip(Xs,ys))

def t2s(lang, s):
    return torch.tensor([lang.w2i[w] for w in s.split()]+[EOS], device=device).view(-1,1)

class Dec(nn.Module):
    def __init__(self, h, o):
        super().__init__()
        self.e = nn.Embedding(o,h)
        self.g = nn.GRU(h,h)
        self.out = nn.Linear(h,o)
    def forward(self, i, h):
        o = F.relu(self.e(i).view(1,1,-1))
        o, h = self.g(o, h)
        return F.log_softmax(self.out(o[0]), dim=1), h

class Enc(nn.Module):
    def __init__(self, inp, h):
        super().__init__()
        self.h = h
        self.e = nn.Embedding(inp,h)
        self.l = nn.LSTM(h,h,bidirectional=True)
        self.fh = nn.Linear(2*h,h)
        self.fc = nn.Linear(2*h,h)
    def forward(self, i, hid):
        emb = self.e(i).view(1,1,-1)
        _, (hn, cn) = self.l(emb, hid)
        h = self.fh(torch.cat([hn[0:1],hn[1:2]],dim=2))
        c = self.fc(torch.cat([cn[0:1],cn[1:2]],dim=2))
        return h, c
    def init(self):
        return (torch.zeros(2,1,self.h,device=device), torch.zeros(2,1,self.h,device=device))

enc = Enc(il.nw, 256).to(device)
dec = Dec(256, ol.nw).to(device)
oe, od = optim.SGD(enc.parameters(),lr=0.01), optim.SGD(dec.parameters(),lr=0.01)
crit = nn.NLLLoss()

for ep in range(5):
    tl = 0
    for inp, tgt in train_pairs:
        it, tt = t2s(il,inp), t2s(ol,tgt)
        oe.zero_grad(); od.zero_grad()
        eh = enc.init()
        for ei in range(it.size(0)):
            h, c = enc(it[ei], eh)
            eh = (h,c)
        dh = h
        di = torch.tensor([[SOS]],device=device)
        loss = 0
        for ti in range(tt.size(0)):
            do, dh = dec(di, dh)
            loss += crit(do, tt[ti])
            di = tt[ti] if random.random()<0.5 else do.topk(1)[1].squeeze().detach()
            if di.item()==EOS: break
        loss.backward()
        oe.step(); od.step()
        tl += loss.item()/tt.size(0)
    print(f"Epoch {ep+1} | Loss: {tl/len(train_pairs):.4f}")

print("\nTest:")
for i in range(5):
    it = t2s(il, test_pairs[i][0])
    eh = enc.init()
    for ei in range(it.size(0)):
        h,c = enc(it[ei], eh)
        eh = (h,c)
    dh = h
    di = torch.tensor([[SOS]],device=device)
    words = []
    for _ in range(MAX_LEN):
        do, dh = dec(di, dh)
        ti = do.topk(1)[1]
        if ti.item()==EOS: break
        words.append(ol.i2w[ti.item()])
        di = ti.squeeze().detach()
    print(f"{test_pairs[i][0]} -> {' '.join(words)}")
