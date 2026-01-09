import librosa
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import gradio as gr
from transformers import AutoImageProcessor, AutoModelForImageClassification
from PIL import Image

DEVICE = "cpu"


# Audio Utilities


def extract_mfcc(audio_file, sr=22050, duration=3, n_mfcc=40, max_len=130):
    y, sr = librosa.load(audio_file, sr=sr)
    y = librosa.util.fix_length(y, size=sr * duration)

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    mfcc = mfcc[:, :max_len]

    if mfcc.shape[1] < max_len:
        pad_width = max_len - mfcc.shape[1]
        mfcc = np.pad(mfcc, ((0, 0), (0, pad_width)))

    mfcc = (mfcc - mfcc.mean()) / (mfcc.std() + 1e-6)
    return torch.tensor(mfcc, dtype=torch.float32).unsqueeze(0).unsqueeze(0)



# 1. Plant Stress Detection


class SoundCNN(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.pool = nn.MaxPool2d(2)

        self.fc1 = nn.Linear(32 * 10 * 32, 64)
        self.fc2 = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.flatten(1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)

stress_model = SoundCNN().to(DEVICE).eval()
stress_labels = ["Normal", "Stressed"]

def predict_stress(audio):
    mfcc = extract_mfcc(audio)
    with torch.no_grad():
        out = stress_model(mfcc)
        probs = F.softmax(out, dim=1)[0]
    return {stress_labels[i]: float(probs[i]) for i in range(2)}



# 2. Plant Disease Detection


processor = AutoImageProcessor.from_pretrained(
    "linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification"
)
disease_model = AutoModelForImageClassification.from_pretrained(
    "linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification"
).eval()

def predict_disease(image: Image.Image):
    inputs = processor(images=image, return_tensors="pt")
    with torch.no_grad():
        logits = disease_model(**inputs).logits
    return disease_model.config.id2label[logits.argmax().item()]


# 3. Pest Detection


class PestCNN(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.pool = nn.MaxPool2d(2)

        self.fc1 = nn.Linear(32 * 10 * 32, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.flatten(1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)

pest_model = PestCNN().eval()
pest_labels = ["Mosquito", "Termite", "Beetle"]

def predict_pest(audio):
    mfcc = extract_mfcc(audio)
    with torch.no_grad():
        out = pest_model(mfcc)
        probs = F.softmax(out, dim=1)[0]
    return {pest_labels[i]: float(probs[i]) for i in range(3)}



# Gradio UI (Correct Way)


with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("## 🌿 Smart Plant Health & Pest Detection System")

    with gr.Tab("🌱 Plant Stress Detection"):
        audio1 = gr.Audio(type="filepath")
        out1 = gr.Label()
        gr.Button("Predict Stress").click(predict_stress, audio1, out1)

    with gr.Tab("🍂 Plant Disease Detection"):
        img = gr.Image(type="pil")
        out2 = gr.Textbox()
        gr.Button("Predict Disease").click(predict_disease, img, out2)

    with gr.Tab("🐜 Pest Detection"):
        audio2 = gr.Audio(type="filepath")
        out3 = gr.Label()
        gr.Button("Detect Pest").click(predict_pest, audio2, out3)

demo.launch()
