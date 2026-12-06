# Tek Görüntü Yansıma Kaldırma Projesi

Bu depo, Sayısal Görüntü İşleme dersi kapsamında geliştirilen **"Fizik-Tabanlı Düşük Rütbeli Katman Ayrıştırma ile Tek Görüntü Yansıma Kaldırma"** projesinin kaynak kodlarını içermektedir.

## Projenin Özgünlüğü
Literatürdeki "kara kutu" yansıma silme yöntemlerinin aksine, bu projede cam yansımalarının fiziksel olarak **düşük rütbeli (low-rank)** bir yapıya sahip olduğu önseli modele entegre edilmiştir. PyTorch ile sıfırdan yazılan çift çıkışlı U-Net mimarisi, yansıma katmanını (R) bağımsız olarak izole edebilmekte ve **Nükleer Norm (Nuclear Norm)** kayıp fonksiyonu ile bu katmanı düşük rütbeli olmaya zorlamaktadır.

## Kullanılan Teknolojiler
- *Dil:* Python
- *Derin Öğrenme Çatısı:* PyTorch (CUDA destekli)
- *Veri Seti:* OpenRR-5k (5.000 hizalı yansımalı/temiz görüntü çifti)
- *Metrikler:* PSNR, SSIM

## Dosya Yapısı
- `train_model.py`: Veri boru hattı, model mimarisi, özgün kayıp fonksiyonu ve eğitim döngüsünü içeren ana kod dosyası.
