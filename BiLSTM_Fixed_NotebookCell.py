# ==========================================
# COMPLETE STANDALONE CELL - BI-LSTM FIXED
# Copy-paste this entire cell and run
# Works even after kernel restart
# ==========================================

# Install dependencies (run once)
import subprocess
import sys
import os

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "torchmetrics"])

# Download data if not exists
if not os.path.exists('data/eng-fra.txt'):
    subprocess.run(["wget", "-q", "http://www.manythings.org/anki/fra-eng.zip"], check=True)
    subprocess.run(["unzip", "-qo", "fra-eng.zip"], check=True)
    os.makedirs('data', exist_ok=True)
    os.rename('fra.txt', 'data/eng-fra.txt')

from __future__ import unicode_literals, print_function, division
from io import open
import unicodedata
import string
import re
import random
import torch
import torch.nn as nn
from torch import optim
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from torchmetrics.text.rouge import ROUGEScore

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Constants
SOS_token = 0
EOS_token = 1
MAX_LENGTH = 15
teacher_forcing_ratio = 0.5

# Lang class
class Lang:
    def __init__(self, name):
        self.name = name
        self.word2index = {}
        self.word2count = {}
        self.index2word = {0: "SOS", 1: "EOS"}
        self.n_words = 2

    def addSentence(self, sentence):
        for word in sentence.split(' '):
            self.addWord(word)

    def addWord(self, word):
        if word not in self.word2index:
            self.word2index[word] = self.n_words
            self.word2count[word] = 1
            self.index2word[self.n_words] = word
            self.n_words += 1
        else:
            self.word2count[word] += 1

# Data preprocessing
def unicodeToAscii(s):
    return ''.join(c for c in unicodedata.normalize('NFD', s) if unicodedata.category(c) != 'Mn')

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
        input_lang = Lang(lang2)
        output_lang = Lang(lang1)
    else:
        input_lang = Lang(lang1)
        output_lang = Lang(lang2)
    return input_lang, output_lang, pairs

eng_prefixes = ("i am", "i m", "he is", "he s", "she is", "she s", "you are", "you re", "we are", "we re", "they are", "they re")

def filterPair(p):
    return len(p[0].split(' ')) < MAX_LENGTH and len(p[1].split(' ')) < MAX_LENGTH and p[1].startswith(eng_prefixes)

def filterPairs(pairs):
    return [pair for pair in pairs if filterPair(pair)]

def prepareData(lang1, lang2, reverse=False):
    input_lang, output_lang, pairs = readLangs(lang1, lang2, reverse)
    pairs = filterPairs(pairs)
    for pair in pairs:
        input_lang.addSentence(pair[0])
        output_lang.addSentence(pair[1])
    return input_lang, output_lang, pairs

# Load data
print("Loading data...")
input_lang, output_lang, pairs = prepareData('eng', 'fra', True)
X = [i[0] for i in pairs]
y = [i[1] for i in pairs]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)
train_pairs = list(zip(X_train, y_train))
test_pairs = list(zip(X_test, y_test))
print(f"Loaded {len(train_pairs)} training pairs, {len(test_pairs)} test pairs")

# Tensor conversion
def indexesFromSentence(lang, sentence):
    return [lang.word2index[word] for word in sentence.split(' ')]

def tensorFromSentence(lang, sentence):
    indexes = indexesFromSentence(lang, sentence)
    indexes.append(EOS_token)
    return torch.tensor(indexes, dtype=torch.long, device=device).view(-1, 1)

def tensorsFromPair(pair):
    return (tensorFromSentence(input_lang, pair[0]), tensorFromSentence(output_lang, pair[1]))

# Decoder (GRU)
class Decoder(nn.Module):
    def __init__(self, hidden_size, output_size):
        super(Decoder, self).__init__()
        self.hidden_size = hidden_size
        self.embedding = nn.Embedding(output_size, hidden_size)
        self.gru = nn.GRU(hidden_size, hidden_size)
        self.out = nn.Linear(hidden_size, output_size)
        self.softmax = nn.LogSoftmax(dim=1)

    def forward(self, input, hidden):
        output = self.embedding(input).view(1, 1, -1)
        output = F.relu(output)
        output, hidden = self.gru(output, hidden)
        output = self.softmax(self.out(output[0]))
        return output, hidden

# FIXED Bi-LSTM Encoder
class EncoderBiLSTM_Fixed(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(EncoderBiLSTM_Fixed, self).__init__()
        self.hidden_size = hidden_size
        self.embedding = nn.Embedding(input_size, hidden_size)
        self.lstm = nn.LSTM(hidden_size, hidden_size, bidirectional=True)

        # KEY FIX: Projection layers
        self.fc_h = nn.Linear(2 * hidden_size, hidden_size)
        self.fc_c = nn.Linear(2 * hidden_size, hidden_size)

    def forward(self, input, hidden):
        embedded = self.embedding(input).view(1, 1, -1)
        output, (h_n, c_n) = self.lstm(embedded, hidden)

        # Concatenate + Project
        h_concat = torch.cat([h_n[0:1], h_n[1:2]], dim=2)
        c_concat = torch.cat([c_n[0:1], c_n[1:2]], dim=2)
        h_merged = self.fc_h(h_concat)
        c_merged = self.fc_c(c_concat)

        return output, (h_merged, c_merged)

    def initHidden(self):
        return (torch.zeros(2, 1, self.hidden_size, device=device),
                torch.zeros(2, 1, self.hidden_size, device=device))

# Training
def train_fixed(input_tensor, target_tensor, encoder, decoder, enc_opt, dec_opt, crit):
    enc_opt.zero_grad()
    dec_opt.zero_grad()

    input_length = input_tensor.size(0)
    target_length = target_tensor.size(0)
    encoder_outputs = torch.zeros(MAX_LENGTH, encoder.hidden_size, device=device)
    loss = 0

    encoder_hidden = encoder.initHidden()

    for ei in range(input_length):
        encoder_output, encoder_hidden = encoder(input_tensor[ei], encoder_hidden)
        encoder_outputs[ei] = encoder_output[0, 0]

    decoder_hidden = encoder_hidden[0]
    decoder_input = torch.tensor([[SOS_token]], device=device)
    use_teacher_forcing = True if random.random() < teacher_forcing_ratio else False

    for di in range(target_length):
        decoder_output, decoder_hidden = decoder(decoder_input, decoder_hidden)
        loss += crit(decoder_output, target_tensor[di])

        if use_teacher_forcing:
            decoder_input = target_tensor[di]
        else:
            topv, topi = decoder_output.topk(1)
            decoder_input = topi.squeeze().detach()
            if decoder_input.item() == EOS_token:
                break

    loss.backward()
    enc_opt.step()
    dec_opt.step()
    return loss.item() / target_length

# Evaluation
def eval_fixed(encoder, decoder, sentence):
    with torch.no_grad():
        input_tensor = tensorFromSentence(input_lang, sentence)
        input_length = input_tensor.size()[0]
        encoder_outputs = torch.zeros(MAX_LENGTH, encoder.hidden_size, device=device)

        encoder_hidden = encoder.initHidden()

        for ei in range(input_length):
            encoder_output, encoder_hidden = encoder(input_tensor[ei], encoder_hidden)
            encoder_outputs[ei] += encoder_output[0, 0]

        decoder_hidden = encoder_hidden[0]
        decoder_input = torch.tensor([[SOS_token]], device=device)
        decoded_words = []

        for di in range(MAX_LENGTH):
            decoder_output, decoder_hidden = decoder(decoder_input, decoder_hidden)
            topv, topi = decoder_output.data.topk(1)

            if topi.item() == EOS_token:
                decoded_words.append('<EOS>')
                break
            else:
                decoded_words.append(output_lang.index2word[topi.item()])

            decoder_input = topi.squeeze().detach()

        return decoded_words

# ROUGE scores
def get_rouge_scores(gt, predict):
    rouge = ROUGEScore()
    metric = rouge(predict, gt)
    return {
        "Rouge1_F1": round(metric["rouge1_fmeasure"].item(), 4),
        "Rouge2_F1": round(metric["rouge2_fmeasure"].item(), 4)
    }

# RUN EXPERIMENT
print("\n" + "="*60)
print("TRAINING CORRECTED BI-LSTM (Concatenation + Projection)")
print("="*60)

enc_fixed = EncoderBiLSTM_Fixed(input_lang.n_words, 256).to(device)
dec_fixed = Decoder(256, output_lang.n_words).to(device)

opt_enc = optim.SGD(enc_fixed.parameters(), lr=0.01)
opt_dec = optim.SGD(dec_fixed.parameters(), lr=0.01)
criterion = nn.NLLLoss()

print("\nTraining...")
for epoch in range(5):
    total_loss = 0
    for pair in train_pairs:
        training_pair = tensorsFromPair(pair)
        loss = train_fixed(training_pair[0], training_pair[1], enc_fixed, dec_fixed, opt_enc, opt_dec, criterion)
        total_loss += loss
    print(f"Epoch {epoch+1}/5 | Loss: {total_loss/len(train_pairs):.4f}")

print("\nEvaluating...")
preds, gts = [], []
for pair in test_pairs:
    output_words = eval_fixed(enc_fixed, dec_fixed, pair[0])
    preds.append(' '.join(output_words).replace('<EOS>', '').strip())
    gts.append(pair[1])

scores = get_rouge_scores(gts, preds)

print("\n" + "="*60)
print("RESULTS")
print("="*60)
print(f"Bi-LSTM OLD (Summation):    Rouge1_F1 = 0.2267")
print(f"Bi-LSTM NEW (Projection):   Rouge1_F1 = {scores['Rouge1_F1']:.4f}")
print(f"Improvement:                {((scores['Rouge1_F1'] - 0.2267) / 0.2267 * 100):+.1f}%")
print(f"\nvs Baseline GRU (0.4567):   {((scores['Rouge1_F1'] - 0.4567) / 0.4567 * 100):+.1f}%")
print("="*60)
print(f"\n✅ Rouge-1 F1: {scores['Rouge1_F1']}")
print(f"✅ Rouge-2 F1: {scores['Rouge2_F1']}")
