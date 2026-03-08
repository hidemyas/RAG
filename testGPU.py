from sentence_transformers import SentenceTransformer
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🚀 Using device: {device}")

model = SentenceTransformer("ytu-ce-cosmos/turkish-e5-large", device=device)

text = ["Trabzon Üniversitesi nerede bulunuyor?"]
emb = model.encode(text)
print("Embedding shape:", emb.shape)

emb_tensor = model.encode(text, convert_to_tensor=True)
print("Device:", emb_tensor.device)
