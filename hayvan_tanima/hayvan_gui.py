import sys
import torch
import torch.nn.functional as F
from torchvision import transforms
from torchvision.datasets import ImageFolder
import timm
from PIL import Image
from PyQt5.QtWidgets import (
    QApplication, QLabel, QPushButton, QFileDialog,
    QWidget, QVBoxLayout, QHBoxLayout, QTextEdit, QFrame
)
from PyQt5.QtGui import QPixmap, QFont
from PyQt5.QtCore import Qt

# === Model ve veri setini hazırla ===
model_path = "vit_trained_best.pth"
data_path = "train/train"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dataset = ImageFolder(data_path)
classes = dataset.classes

model = timm.create_model('vit_base_patch16_224', pretrained=False, num_classes=len(classes))
model.load_state_dict(torch.load(model_path, map_location=device))
model.to(device)
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

# === Arayüz sınıfı (Dark Mode ve Türkçe) ===
class AnimalClassifierApp(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("🐾 Hayvan Tanıma Sistemi")
        self.setFixedSize(1000, 600)
        self.setStyleSheet("background-color: #1e1e2f; color: #ecf0f1;")

        ana_düzen = QHBoxLayout()

        # Sol panel
        sol_düzen = QVBoxLayout()

        başlık = QLabel("🐶 Hayvan Tanıma Sistemi")
        başlık.setFont(QFont("Segoe UI", 20, QFont.Bold))
        başlık.setStyleSheet("color: #f1c40f;")
        başlık.setAlignment(Qt.AlignLeft)
        sol_düzen.addWidget(başlık)

        # Görsel kutusu
        self.görsel_alanı = QFrame()
        self.görsel_alanı.setStyleSheet("border: 2px dashed #7f8c8d;")
        self.görsel_alanı.setFixedSize(600, 450)

        self.görsel = QLabel("📁 Bir görsel yükleyin")
        self.görsel.setAlignment(Qt.AlignCenter)
        self.görsel.setScaledContents(True)
        self.görsel.setFixedSize(580, 430)

        görsel_düzen = QVBoxLayout(self.görsel_alanı)
        görsel_düzen.addWidget(self.görsel)
        sol_düzen.addWidget(self.görsel_alanı)

        # Buton
        self.düğme = QPushButton("📤 Görsel Yükle ve Tahmin Et")
        self.düğme.setStyleSheet("""
            QPushButton {
                background-color: #9b59b6;
                color: white;
                padding: 10px;
                border-radius: 8px;
                font-size: 14px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #8e44ad;
            }
        """)
        self.düğme.clicked.connect(self.tahmin_et)
        sol_düzen.addWidget(self.düğme)

        ana_düzen.addLayout(sol_düzen)

        # Sağ panel - Sonuçlar
        self.sonuç_kutusu = QTextEdit()
        self.sonuç_kutusu.setReadOnly(True)
        self.sonuç_kutusu.setStyleSheet("""
            QTextEdit {
                background-color: #2c3e50;
                border: none;
                padding: 20px;
                font-size: 15px;
                font-family: Consolas;
                color: #ecf0f1;
            }
        """)
        self.sonuç_kutusu.setFixedWidth(320)
        ana_düzen.addWidget(self.sonuç_kutusu)

        self.setLayout(ana_düzen)

    def tahmin_et(self):
        dosya_yolu, _ = QFileDialog.getOpenFileName(self, "Görsel Seç", "", "Görsel Dosyaları (*.png *.jpg *.jpeg *.bmp)")
        if dosya_yolu:
            pixmap = QPixmap(dosya_yolu).scaled(580, 430, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            self.görsel.setPixmap(pixmap)

            görüntü = Image.open(dosya_yolu).convert("RGB")
            tensör = transform(görüntü).unsqueeze(0).to(device)

            with torch.no_grad():
                çıktı = model(tensör)
                olasılıklar = F.softmax(çıktı, dim=1)
                topk_skorlar, topk_indeksler = torch.topk(olasılıklar, k=5)

                sonuç_metni = ""
                for i in range(5):
                    sınıf_adı = classes[topk_indeksler[0][i].item()]
                    güven = topk_skorlar[0][i].item() * 100
                    sonuç_metni += f"• {sınıf_adı} — %{güven:.2f}\n"

                self.sonuç_kutusu.setText(sonuç_metni)

# === Uygulamayı başlat ===
if __name__ == "__main__":
    app = QApplication(sys.argv)
    pencere = AnimalClassifierApp()
    pencere.show()
    sys.exit(app.exec_())
