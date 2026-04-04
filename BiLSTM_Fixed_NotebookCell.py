# ==========================================
# CORRECTED BI-LSTM - ONE COMPLETE CELL
# Just copy-paste this entire cell and run it
# ==========================================

# 1. Define the FIXED Bi-LSTM Encoder
class EncoderBiLSTM_Fixed(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(EncoderBiLSTM_Fixed, self).__init__()
        self.hidden_size = hidden_size
        self.embedding = nn.Embedding(input_size, hidden_size)
        self.lstm = nn.LSTM(hidden_size, hidden_size, bidirectional=True)

        # KEY FIX: Projection layers to merge 512 → 256
        self.fc_h = nn.Linear(2 * hidden_size, hidden_size)
        self.fc_c = nn.Linear(2 * hidden_size, hidden_size)

    def forward(self, input, hidden):
        embedded = self.embedding(input).view(1, 1, -1)
        output, (h_n, c_n) = self.lstm(embedded, hidden)

        # Concatenate + Project (instead of sum)
        h_concat = torch.cat([h_n[0:1], h_n[1:2]], dim=2)
        c_concat = torch.cat([c_n[0:1], c_n[1:2]], dim=2)
        h_merged = self.fc_h(h_concat)
        c_merged = self.fc_c(c_concat)

        return output, (h_merged, c_merged)

    def initHidden(self):
        return (torch.zeros(2, 1, self.hidden_size, device=device),
                torch.zeros(2, 1, self.hidden_size, device=device))


# 2. Training function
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


# 3. Evaluation function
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


# 4. RUN THE EXPERIMENT
print("\n" + "="*60)
print("TRAINING CORRECTED BI-LSTM (Concatenation + Projection)")
print("="*60)

# Initialize
enc_fixed = EncoderBiLSTM_Fixed(input_lang.n_words, 256).to(device)
dec_fixed = Decoder(256, output_lang.n_words).to(device)

opt_enc = optim.SGD(enc_fixed.parameters(), lr=0.01)
opt_dec = optim.SGD(dec_fixed.parameters(), lr=0.01)
criterion = nn.NLLLoss()

# Train
print("\nTraining...")
for epoch in range(5):
    total_loss = 0
    for pair in train_pairs:
        training_pair = tensorsFromPair(pair)
        loss = train_fixed(training_pair[0], training_pair[1], enc_fixed, dec_fixed, opt_enc, opt_dec, criterion)
        total_loss += loss
    print(f"Epoch {epoch+1}/5 | Loss: {total_loss/len(train_pairs):.4f}")

# Evaluate
print("\nEvaluating...")
preds, gts = [], []
for pair in test_pairs:
    output_words = eval_fixed(enc_fixed, dec_fixed, pair[0])
    preds.append(' '.join(output_words).replace('<EOS>', '').strip())
    gts.append(pair[1])

scores = get_rouge_scores(gts, preds)

# Results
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
