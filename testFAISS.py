import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("ytu-ce-cosmos/turkish-e5-large", device="cuda")

texts = ["AI for healthcare", "kickboxing analysis", "graph neural networks"]
embeddings = model.encode(texts, convert_to_tensor=False, device="cuda")

# Build GPU index
d = embeddings.shape[1]
index = faiss.IndexFlatL2(d)
gpu_index = faiss.index_cpu_to_gpu(faiss.StandardGpuResources(), 0, index)

gpu_index.add(np.array(embeddings, dtype=np.float32))

# Query
query = model.encode(["sports analysis"], convert_to_tensor=False, device="cuda")
distances, indices = gpu_index.search(np.array(query, dtype=np.float32), k=2)
print(indices)
