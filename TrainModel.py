import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from tqdm import tqdm
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
import numpy as np

# Cihaz Ayarları
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Kullanılan Donanım: {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}")

# Veri Seti Sınıfı (RAM'e yükleme optimizasyonu)
class HizliDataset(Dataset):
    def __init__(self, blended_dir, trans_dir, transform=None):
        self.transform = transform
        self.dosyalar = [f for f in os.listdir(blended_dir) if f.endswith('.jpg')]
        self.veriler = []
        for dosya in self.dosyalar:
            b_img = Image.open(os.path.join(blended_dir, dosya)).convert("RGB")
            t_img = Image.open(os.path.join(trans_dir, dosya)).convert("RGB")
            if self.transform:
                b_img, t_img = self.transform(b_img), self.transform(t_img)
            self.veriler.append((b_img, t_img))

    def __len__(self): return len(self.dosyalar)
    def __getitem__(self, idx): return self.veriler[idx]

# Dönüşümler
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

# Fizik Tabanlı U-Net Mimarisi
class FizikUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = nn.Sequential(nn.Conv2d(3, 64, 3, padding=1), nn.ReLU(), nn.Conv2d(64, 64, 3, padding=1), nn.ReLU())
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = nn.Sequential(nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.Conv2d(128, 128, 3, padding=1), nn.ReLU())
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = nn.Sequential(nn.Conv2d(128, 256, 3, padding=1), nn.ReLU(), nn.Conv2d(256, 256, 3, padding=1), nn.ReLU())
        self.up1 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec1 = nn.Sequential(nn.Conv2d(256, 128, 3, padding=1), nn.ReLU(), nn.Conv2d(128, 128, 3, padding=1), nn.ReLU())
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec2 = nn.Sequential(nn.Conv2d(128, 64, 3, padding=1), nn.ReLU(), nn.Conv2d(64, 64, 3, padding=1), nn.ReLU())
        self.out_t = nn.Conv2d(64, 3, 1)
        self.out_r = nn.Conv2d(64, 3, 1)
        
    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        d1 = self.dec1(torch.cat([self.up1(e3), e2], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d1), e1], dim=1))
        return torch.tanh(self.out_t(d2)), torch.tanh(self.out_r(d2))

# Özgün Nükleer Norm (Low-Rank) Kayıp Fonksiyonu
def nuclear_norm_loss(yansima):
    B, C, H, W = yansima.shape
    return torch.linalg.matrix_norm(yansima.view(B*C, H, W), ord='nuc').mean()

if __name__ == "__main__":
    base_dir = "./OpenRR-5k"
    train_dataset = HizliDataset(os.path.join(base_dir, "trian_5k/blended"), os.path.join(base_dir, "trian_5k/transmission_layer"), transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)

    model = FizikUNet().to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    l1_loss = nn.L1Loss()

    epochs = 15
    print(f"\nEğitim Başlıyor ({epochs} Epoch)...")
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        for girdi, temiz in train_loader:
            girdi, temiz = girdi.to(device), temiz.to(device)
            tahmin_temiz, tahmin_yansima = model(girdi)
            gercek_yansima = girdi - temiz
            
            # Fizik Tabanlı Kayıp (Temizlik - Yansıma - Yeniden Yapılandırma - Nükleer Norm)
            loss = l1_loss(tahmin_temiz, temiz) + 10.0 * l1_loss(tahmin_yansima, gercek_yansima) + 1.0 * l1_loss(tahmin_temiz + tahmin_yansima, girdi) + 0.01 * nuclear_norm_loss(tahmin_yansima)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        print(f"Epoch {epoch+1}/{epochs} bitti. Hata: {epoch_loss/len(train_loader):.4f}")

    # Modeli kaydet
    torch.save(model.state_dict(), "reflection_model.pth")
    print("Model ağırlıkları kaydedildi.")
