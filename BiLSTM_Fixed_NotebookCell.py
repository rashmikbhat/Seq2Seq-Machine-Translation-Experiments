# COMPLETE STANDALONE - BI-LSTM FIXED
# Works even after kernel restart

from __future__ import unicode_literals, print_function, division
from io import open
import unicodedata, string, re, random
import torch
import torch.nn as nn
from torch import optim
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from torchmetrics.text.rouge import ROUGEScore

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SOS_token, EOS_token, MAX_LENGTH = 0, 1, 15
teacher_forcing_ratio = 0.5

class Lang:
    def __init__(self, name):
        self.name = name
        self.word2index, self.word2count = {}, {}
        self.index2word = {0: "SOS", 1: "EOS"}
        self.n_words = 2
    def addSentence(self, sentence):
        for word in sentence.split(' '): self.addWord(word)
    def addWord(self, word):
        if word not in self.word2index:
            self.word2index[word] = self.n_words
            self.word2count[word] = 1
            self.index2word[self.n_words] = word
            self.n_words += 1
        else:
            self.word2count[word] += 1

def unicodeToAscii(s): return ''.join(c for c in unicodedata.normalize('NFD', s) if unicodedata.category(c) != 'Mn')
def normalizeString(s):
    s = unicodeToAscii(s.lower().strip())
    s = re.sub(r"([.!?])", r" \1", s)
    s = re.sub(r"[^a-zA-Z.!?]+", r" ", s)
    return s

def readLangs(lang1, lang2, reverse=False):
    lines = open('data/%s-%s.txt' % (lang1, lang2), encoding='utf-8').read().strip().split('\n')
    pairs = [[normalizeString(s) for s in l.split('\t')[:2]] for l in lines]
    if reverse:
        pairs = [list(reversed(p)) for p in pairs]
        input_lang, output_lang = Lang(lang2), Lang(lang1)
    else:
        input_lang, output_lang = Lang(lang1), Lang(lang2)
    return input_lang, output_lang, pairs

eng_prefixes = ("i am", "i m", "he is", "he s", "she is", "she s", "you are", "you re", "we are", "we re", "they are", "they re")
def filterPair(p): return len(p[0].split(' ')) < MAX_LENGTH and len(p[1].split(' ')) < MAX_LENGTH and p[1].startswith(eng_prefixes)
def filterPairs(pairs): return [pair for pair in pairs if filterPair(pair)]

def prepareData(lang1, lang2, reverse=False):
    input_lang, output_lang, pairs = readLangs(lang1, lang2, reverse)
    pairs = filterPairs(pairs)
    for pair in pairs:
        input_lang.addSentence(pair[0])
        output_lang.addSentence(pair[1])
    return input_lang, output_lang, pairs

print("Loading data...")
input_lang, output_lang, pairs = prepareData('eng', 'fra', True)
X, y = [i[0] for i in pairs], [i[1] for i in pairs]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)
train_pairs, test_pairs = list(zip(X_train, y_train)), list(zip(X_test, y_test))
print(f"Loaded {len(train_pairs)} train, {len(test_pairs)} test pairs")

def tensorFromSentence(lang, sentence):
    indexes = [lang.word2index[word] for word in sentence.split(' ')]
    indexes.append(EOS_token)
    return torch.tensor(indexes, dtype=torch.long, device=device).view(-1, 1)
def tensorsFromPair(pair): return (tensorFromSentence(input_lang, pair[0]), tensorFromSentence(output_lang, pair[1]))

class Decoder(nn.Module):
    def __init__(self, hidden_size, output_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.embedding = nn.Embedding(output_size, hidden_size)
        self.gru = nn.GRU(hidden_size, hidden_size)
        self.out = nn.Linear(hidden_size, output_size)
    def forward(self, input, hidden):
        output = F.relu(self.embedding(input).view(1, 1, -1))
        output, hidden = self.gru(output, hidden)
        return F.log_softmax(self.out(output[0]), dim=1), hidden

class EncoderBiLSTM_Fixed(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.embedding = nn.Embedding(input_size, hidden_size)
        self.lstm = nn.LSTM(hidden_size, hidden_size, bidirectional=True)
        self.fc_h = nn.Linear(2 * hidden_size, hidden_size)
        self.fc_c = nn.Linear(2 * hidden_size, hidden_size)
    def forward(self, input, hidden):
        embedded = self.embedding(input).view(1, 1, -1)
        output, (h_n, c_n) = self.lstm(embedded, hidden)
        h_merged = self.fc_h(torch.cat([h_n[0:1], h_n[1:2]], dim=2))
        c_merged = self.fc_c(torch.cat([c_n[0:1], c_n[1:2]], dim=2))
        return output, (h_merged, c_merged)
    def initHidden(self):
        return (torch.zeros(2, 1, self.hidden_size, device=device),
                torch.zeros(2, 1, self.hidden_size, device=device))

def train_fixed(input_tensor, target_tensor, encoder, decoder, enc_opt, dec_opt, crit):
    enc_opt.zero_grad(); dec_opt.zero_grad()
    loss = 0
    encoder_hidden = encoder.initHidden()
    for ei in range(input_tensor.size(0)):
        _, encoder_hidden = encoder(input_tensor[ei], encoder_hidden)
    decoder_hidden = encoder_hidden[0]
    decoder_input = torch.tensor([[SOS_token]], device=device)
    use_tf = random.random() < teacher_forcing_ratio
    for di in range(target_tensor.size(0)):
        decoder_output, decoder_hidden = decoder(decoder_input, decoder_hidden)
        loss += crit(decoder_output, target_tensor[di])
        decoder_input = target_tensor[di] if use_tf else decoder_output.topk(1)[1].squeeze().detach()
        if decoder_input.item() == EOS_token: break
    loss.backward(); enc_opt.step(); dec_opt.step()
    return loss.item() / target_tensor.size(0)

def eval_fixed(encoder, decoder, sentence):
    with torch.no_grad():
        input_tensor = tensorFromSentence(input_lang, sentence)
        encoder_hidden = encoder.initHidden()
        for ei in range(input_tensor.size(0)):
            _, encoder_hidden = encoder(input_tensor[ei], encoder_hidden)
        decoder_hidden = encoder_hidden[0]
        decoder_input = torch.tensor([[SOS_token]], device=device)
        decoded_words = []
        for _ in range(MAX_LENGTH):
            decoder_output, decoder_hidden = decoder(decoder_input, decoder_hidden)
            topi = decoder_output.topk(1)[1]
            if topi.item() == EOS_token: break
            decoded_words.append(output_lang.index2word[topi.item()])
            decoder_input = topi.squeeze().detach()
        return decoded_words

print("\nTraining Bi-LSTM Fixed...")
enc = EncoderBiLSTM_Fixed(input_lang.n_words, 256).to(device)
dec = Decoder(256, output_lang.n_words).to(device)
opt_enc = optim.SGD(enc.parameters(), lr=0.01)
opt_dec = optim.SGD(dec.parameters(), lr=0.01)
criterion = nn.NLLLoss()

for epoch in range(5):
    total_loss = sum(train_fixed(tensorsFromPair(pair)[0], tensorsFromPair(pair)[1], enc, dec, opt_enc, opt_dec, criterion) for pair in train_pairs)
    print(f"Epoch {epoch+1}/5 | Loss: {total_loss/len(train_pairs):.4f}")

print("\nEvaluating...")
preds, gts = [], []
for pair in test_pairs:
    preds.append(' '.join(eval_fixed(enc, dec, pair[0])))
    gts.append(pair[1])

rouge = ROUGEScore()
metric = rouge(preds, gts)
score = round(metric["rouge1_fmeasure"].item(), 4)
print(f"\nBi-LSTM OLD: 0.2267\nBi-LSTM NEW: {score}\nImprovement: {((score-0.2267)/0.2267*100):+.1f}%")
