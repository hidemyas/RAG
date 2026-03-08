<div align="center">
  <img src="assets/rag_architecture_diagram.png" alt="RAG Architecture Diagram" width="100%">
  
  # 🎓  Üniversite Yapay Zeka Asistanı (RAG Sistemi)
  
  **Yerel LLM ve Vektör Veritabanları kullanılarak geliştirilmiş, PDF tabanlı Türkçe Soru-Cevap (RAG) Sistemi.**
</div>

## 📌 Proje Özeti
Bu proje, ** Üniversite** (ve isteğe bağlı olarak diğer kurumlar) için özel olarak geliştirilmiş bir **Retrieval-Augmented Generation (RAG)** sistemidir. Sistem, kuruma ait PDF belgelerini (örneğin; yönetmelikler, bilgi işlem belgeleri, kılavuzlar) işleyerek parçalara ayırır, vektör formatına dönüştürür ve kullanıcıların sorularına yerel olarak çalışan yapay zeka modelleri (Ollama) ile tamamen Türkçe, doğru ve bağlama dayalı cevaplar üretir.

## ✨ Temel Özellikler
- **📄 PDF Doküman İşleme**: Kurumsal belgeler otomatik olarak okunur (`pypdf`) ve anlamlı metin parçalarına (chunks) bölünür.
- **🧠 Gelişmiş Vektör Veritabanı Seçenekleri**: 
  - `ChromaDB` entegrasyonu (`RAG_training.py` ile)
  - `FAISS` yüksek performanslı indeksleme (`RAG_training_FAISS.py` ve `testOLlamaYildizUni.py` ile)
- **🇹🇷 Yerli ve Yüksek Başarılı Modeller**:
  - Gömme (Embedding) Modeli: YTU Cosmos tarafından eğitilmiş `ytu-ce-cosmos/turkish-e5-large`
  - Yerel Dil Modeli (LLM): Ollama üzerinde koşan `llama3` veya `Turkish-Llama-8b-Instruct-v0.1-GGUF`.
- **🖥️ Kullanıcı Dostu Arayüz**: `Gradio` kullanılarak geliştirilmiş, tarayıcı üzerinden kolayca erişilebilen modern ve hızlı web arayüzü.
- **🔒 Tamamen Yerel ve Güvenli**: Tüm veri işleme, cümle vektörleştirme ve cevap üretme süreçleri yerel cihazda gerçekleşir, veriler dışarıya aktarılmaz. Yüksek hızlı işlemler için GPU hızlandırması (CUDA) desteklenir.

## 🏗️ Proje Mimarisi
Proje yapısı temel RAG adımlarından oluşmaktadır:
1. **Veri Yükleme**: `../pdfs` dizinindeki tüm PDF dosyaları okunarak sisteme aktarılır.
2. **Parçalama (Chunking)**: Metinler optimum token limitleriyle (örn: 512 token) anlamlı parçalara bölünür.
3. **Vektörleştirme**: Metin parçaları GPU üzerinde çalışan model kullanılarak embedding (gömme) vektörlerine dönüştürülür.
4. **Veritabanına Kayıt**: Çıkarılan bu vektörler anlamsal yakınlık ölçümü yapabilmek için `ChromaDB` veya `FAISS` içerisine kaydedilir.
5. **Geri Çağırma (Retrieval)**: Kullanıcının sorduğu soruya en yakın bağlamlar hızlıca veritabanından çekilir.
6. **Cevap Üretimi (Generation)**: Çekilen veri Ollama modeline bir bağlam (context) olarak sağlanarak Türkçe ve doğal bir cevap üretmesi sağlanır.

## 📂 Dosya Yapısı
- **`RAG_training.py`**: Vektör veritabanı olarak ChromaDB kullanılan, veritabanının eğitildiği (veya testinin yapıldığı) temel sistem kodları.
- **`RAG_training_FAISS.py`**: Vektör veritabanı olarak meta'nın çok daha hızlı olan FAISS kütüphanesini kullanan ana versiyon.
- **`testOLlamaYildizUni.py`**: YTU Cosmos LLM modeli ve FAISS kullanarak özelleştirilmiş RAG / Chatbot test arayüz betiği.
- **`FAISS_Index/` & `FAISS_Metadata.pkl`**: FAISS yapısına ait olan fiziksel index (vektörler) ve doküman üstveri (metadata) kayıtları. (Sistem tarafından otomatik oluşturulur)
- **`ChromaDBData/`**: ChromaDB kalıcı veritabanı dosyalarının tutulduğu dizin. (Sistem tarafından otomatik oluşturulur)
- **`../pdfs/`**: Sisteme bilgi tabanı sağlamak için sisteme eklenecek olan eğitici PDF dokümanlarının bulunması gereken veri dizinidir.

## 🚀 Kurulum ve Başlangıç

### Gereksinimler
Projenin sorunsuz çalışması için ortamınızda aşağıdaki bağımlılıkların bulunması tavsiye edilmektedir:
- Python 3.9 veya daha üzeri bir versiyon
- CUDA destekli bir NVIDIA Ekran Kartı (Zorunlu değil, ancak performans için şiddetle tavsiyedir)
- **Ollama**: Yerel LLM sunucusu uygulamasının bilgisayarınıza kurulu olması gerekir. (Kullanılan modele göre: `llama3`, veya `hf.co/ytu-ce-cosmos/Turkish-Llama-8b-Instruct-v0.1-GGUF:Q4_K_M` indirilmiş olmalıdır)

### Adım Adım Kurulum
1. **Gerekli Python paketlerini bilgisayarınıza kurun:**
   ```bash
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
   pip install langchain langchain-text-splitters chromadb faiss-cpu pypdf gradio sentence-transformers IPython requests numpy
   ```
2. **Ollama Kurulumu ve Modelin İndirilmesi:**
   Ollama'nın arka planda açık olduğundan emin olun ve aşağıdaki komutla Llama 3 modelini sisteminize çekin:
   ```bash
   ollama run llama3
   ```
3. **Eğitim Verilerini Hazırlayın:**
   Projeyi çalıştırdığınız (yani `.py` dosyalarının bulunduğu) klasörün hemen **bir üst dizininde** `pdfs` adında bir klasör (`../pdfs`) oluşturun ve kurumsal PDF verilerinizi bu klasör içerisine yükleyin.

### Kullanım

Kod dosyaları terminal üzerinden çağırıldığında üç farklı çalıştırma modundan birinin seçilmesini ister:
- **Mod 1 (Eğitim - Train)**: `../pdfs` içindeki tüm belgeleri okur, vektörleştirir ve veritabanını oluşturur / sıfırlar. 
- **Mod 2 (Test)**: Arayüzsüz olarak komut satırı üzerinden soru-cevap testi yapar.
- **Mod 3 (ChatBot)**: Gradio web arayüzünü ayağa kaldırır ve tarayıcınız üzerinden görsel bir sohbet penceresi başlatır.

Örneğin, FAISS tabanlı ve arayüzlü RAG sistemini başlatmak için:
```bash
python RAG_training_FAISS.py
# Gelen logda 'Enter 1 to train, 2 to test and 3 to start ChatBot:' sorusuna 3 yazıp Enter'a basınız.
```

> ⚠️ **Not:** İlk çalıştırma işleminde geçerli bir FAISS / ChromaDB Index'iniz bulunmadığından illaki **Mod 1** seçilerek sistemin PDF'ler ile veri tabanını oluşturması sağlanmalıdır.

## 💡 İpuçları & Performans
- Kod içerisindeki `torch.backends.cudnn.benchmark = True` ibaresi sayesinde model GPU'nun hesaplama gücünden optimum faydalanacak şekilde tasarlanmıştır.
- PDF dosyalarınız çok büyükse ve parçalama / gömme sırasında sisteminiz de bir bellek sıkıntısı olursa script içindeki `tokens_per_chunk` veya `chunk_size` limitlerini ufalaltmayı deneyebilirsiniz.
- Cevap kalitesini arttırmak için RAG_training çalışıyorken debug modunda *Document Text* bölümlerini ve uzaklık (distance) ölçümlerini inceleyerek vektörlerin bağlama ne kadar hitap ettiğini görebilirsiniz.
  
---
*Bu sistem, kurumlar için tamamen maliyetsiz ve güvenli bir yerel yapay zeka entegrasyonu sunmak amacıyla tasarlanmıştır.*
