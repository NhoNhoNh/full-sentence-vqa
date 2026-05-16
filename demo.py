import os
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms
from PIL import Image
import pickle
import string
import nltk
import gradio as gr
from collections import Counter

# ==========================================
# 1. CẤU HÌNH & ĐỊNH NGHĨA VOCABULARY
# ==========================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_SEQ_LEN_Q, MAX_SEQ_LEN_A = 15, 25
PAD_IDX, SOS_IDX, EOS_IDX, UNK_IDX = 0, 1, 2, 3
EMBED_SIZE, HIDDEN_SIZE, ATTENTION_SIZE = 256, 512, 256

def normalize_text(text):
    text = text.lower().translate(str.maketrans('', '', string.punctuation))
    return text.strip()

class Vocabulary:
    def __init__(self, freq_threshold):
        self.itos = {0: "<PAD>", 1: "<SOS>", 2: "<EOS>", 3: "<UNK>"}
        self.stoi = {"<PAD>": 0, "<SOS>": 1, "<EOS>": 2, "<UNK>": 3}
        self.freq_threshold = freq_threshold
        self.word_counts = Counter()

    def __len__(self): return len(self.itos)

    def build_vocabulary(self, sentence_list):
        pass # Không cần dùng trong lúc inference

    def numericalize(self, text):
        return [self.stoi.get(token, UNK_IDX) for token in nltk.word_tokenize(normalize_text(text))]

# Đường dẫn đến file Vocab đã lưu trong lúc train
VOCAB_PATH = r"D:\Hk2-25-26\DEEP LEARNING\GK\vqa_data\vqa_vocab.pkl"
with open(VOCAB_PATH, 'rb') as f:
    vocabs = pickle.load(f)
    
q_vocab = vocabs['q_vocab']
a_vocab = vocabs['a_vocab']
Q_VOCAB_SIZE, A_VOCAB_SIZE = len(q_vocab), len(a_vocab)

# ==========================================
# 2. KHAI BÁO LẠI KIẾN TRÚC MÔ HÌNH
# ==========================================
class CNNEncoder(nn.Module):
    def __init__(self, use_attention=False):
        super().__init__()
        resnet = models.resnet18(weights=None) 
        self.use_attention = use_attention
        self.cnn = nn.Sequential(*list(resnet.children())[:-2]) if use_attention else nn.Sequential(*list(resnet.children())[:-1])
        
    def forward(self, images):
        features = self.cnn(images)
        if self.use_attention:
            return features.view(features.size(0), features.size(1), -1).transpose(1, 2)
        return features.view(features.size(0), -1)

class QuestionEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(Q_VOCAB_SIZE, EMBED_SIZE, padding_idx=PAD_IDX)
        self.lstm = nn.LSTM(EMBED_SIZE, HIDDEN_SIZE, batch_first=True)

    def forward(self, questions):
        outputs, (hidden, cell) = self.lstm(self.embedding(questions))
        return outputs, hidden

class BahdanauAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.W_h = nn.Linear(512, ATTENTION_SIZE, bias=False)
        self.W_s = nn.Linear(HIDDEN_SIZE, ATTENTION_SIZE, bias=False)
        self.v = nn.Linear(ATTENTION_SIZE, 1, bias=False)
        self.softmax = nn.Softmax(dim=1)

    def forward(self, img_feat, dec_hidden):
        img_proj = self.W_h(img_feat)
        dec_proj = self.W_s(dec_hidden).unsqueeze(1)
        energy = self.v(torch.tanh(img_proj + dec_proj))
        attn_weights = self.softmax(energy)
        context = torch.bmm(attn_weights.transpose(1, 2), img_feat).squeeze(1)
        return context, attn_weights.squeeze(2)

class FSVQAModel(nn.Module):
    def __init__(self, use_attention=True):
        super().__init__()
        self.use_attention = use_attention
        self.cnn = CNNEncoder(use_attention=use_attention)
        self.q_rnn = QuestionEncoder()
        self.embedding = nn.Embedding(A_VOCAB_SIZE, EMBED_SIZE, padding_idx=PAD_IDX)
        
        if self.use_attention:
            self.attention = BahdanauAttention()
            self.decoder_lstm = nn.LSTM(EMBED_SIZE + 512, HIDDEN_SIZE, batch_first=True)
        else:
            self.fc_init = nn.Linear(512 + HIDDEN_SIZE, HIDDEN_SIZE)
            self.decoder_lstm = nn.LSTM(EMBED_SIZE, HIDDEN_SIZE, batch_first=True)
            
        self.fc_out = nn.Linear(HIDDEN_SIZE, A_VOCAB_SIZE)

    def forward(self, images, questions, max_len=MAX_SEQ_LEN_A):
        batch_size = images.size(0)
        outputs = torch.zeros(batch_size, max_len, A_VOCAB_SIZE).to(DEVICE)
        
        img_feat = self.cnn(images)
        _, q_hidden = self.q_rnn(questions)
        q_hidden = q_hidden.squeeze(0)

        if self.use_attention:
            dec_hidden = q_hidden
        else:
            dec_hidden = torch.relu(self.fc_init(torch.cat((img_feat, q_hidden), dim=1)))

        dec_cell = torch.zeros(1, batch_size, HIDDEN_SIZE).to(DEVICE)
        x = torch.full((batch_size, 1), SOS_IDX, dtype=torch.long, device=DEVICE)

        for t in range(1, max_len):
            embedded = self.embedding(x).squeeze(1)
            if self.use_attention:
                context, _ = self.attention(img_feat, dec_hidden)
                lstm_input = torch.cat((embedded, context), dim=1).unsqueeze(1)
            else:
                lstm_input = embedded.unsqueeze(1)

            out, (dec_hidden_un, dec_cell) = self.decoder_lstm(lstm_input, (dec_hidden.unsqueeze(0), dec_cell))
            dec_hidden = dec_hidden_un.squeeze(0)
            
            prediction = self.fc_out(dec_hidden)
            outputs[:, t, :] = prediction
            x = prediction.argmax(1).unsqueeze(1)
        return outputs

# ==========================================
# 3. HÀM DỰ ĐOÁN
# ==========================================
def predict_answer(image, question):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Chuyển đổi ảnh sang tensor
    image_tensor = transform(image).unsqueeze(0).to(DEVICE)

    # Chuyển đổi câu hỏi sang tensor
    q_text = question.lower().translate(str.maketrans('', '', string.punctuation)).strip()
    q_tokens = [q_vocab.stoi.get(token, UNK_IDX) for token in nltk.word_tokenize(q_text)]
    q_padded = q_tokens[:MAX_SEQ_LEN_Q] + [PAD_IDX] * max(0, MAX_SEQ_LEN_Q - len(q_tokens))
    q_tensor = torch.tensor(q_padded, dtype=torch.long).unsqueeze(0).to(DEVICE)

    # Dự đoán
    with torch.no_grad():
        output = model(image_tensor, q_tensor)
        preds = output.argmax(dim=-1)[0]
    
    # Giải mã câu trả lời
    words = []
    for idx in preds:
        idx = idx.item()
        if idx == EOS_IDX: break
        if idx not in [PAD_IDX, SOS_IDX]: 
            words.append(a_vocab.itos.get(idx, "<UNK>"))
            
    return " ".join(words).capitalize()

# ==========================================
# 4. CHẠY DEMO GRADIO
# ==========================================
if __name__ == "__main__":
    print("[*] Đang tải mô hình...")
    model = FSVQAModel(use_attention=True).to(DEVICE)
    
    # Load trọng số model đã train
    model.load_state_dict(torch.load('best_model_attn.pth', map_location=DEVICE))
    model.eval()
    
    # Định nghĩa giao diện Gradio
    demo = gr.Interface(
        fn=predict_answer,
        inputs=[gr.Image(type="pil"), gr.Textbox(label="Ask your question")],
        outputs=gr.Textbox(label="Answer"),
        title="FS-VQA: Visual Question Answering Demo",
        description="Tải ảnh lên và đặt câu hỏi tiếng Anh về bức ảnh.",
        examples=[
            [r"D:\Hk2-25-26\DEEP LEARNING\GK\vqa_data\val2014\COCO_val2014_000000000042.jpg", "What is the dog doing?"],
            [r"D:\Hk2-25-26\DEEP LEARNING\GK\vqa_data\val2014\COCO_val2014_000000000257.jpg", "What color is the car?"],
            [r"D:\Hk2-25-26\DEEP LEARNING\GK\vqa_data\val2014\COCO_val2014_000000001448.jpg", "What is this animal?"]
        ]
    )
    
    # Chạy demo
    demo.launch()