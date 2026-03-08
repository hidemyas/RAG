import os
import shutil
import torch
import numpy as np
import requests
import gradio as gr
from pypdf import PdfReader
from IPython.display import display, Markdown
from langchain_text_splitters import RecursiveCharacterTextSplitter, SentenceTransformersTokenTextSplitter
from sentence_transformers import SentenceTransformer
import faiss
import pickle
import textwrap
# --------------------- GPU CONFIG --------------------- #
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision("high")

# --------------------- PARAMETERS --------------------- #
collection_name = "truChatBot"
dizin = "../pdfs"
sentence_transformer_model = "ytu-ce-cosmos/turkish-e5-large"
faiss_index_path = "FAISS_Index"
metadata_path = "FAISS_Metadata.pkl"

# --------------------- Embedding Model --------------------- #
embedding_model = SentenceTransformer(sentence_transformer_model, device=device)
print("✅ SentenceTransformer moved to GPU successfully.")

# --------------------- Ollama Chat --------------------- #
class OllamaChat:
    def __init__(self, model='llama3:latest', system_instruction=''):
        self.model = model
        self.history = [
            {"role": "system", "content": "Sen bir Türkçe asistanısın. Tüm cevapları Türkçe ver."},
            {"role": "user", "content": "Sen Trabzon Üniversitesi için geliştirilmiş yapay zeka asistanısın"},
        ]
        if system_instruction:
            self.history.append({"role": "system", "content": system_instruction})

    def send_message(self, message):
        self.history.append({"role": "user", "content": message})
        response = requests.post(
            'http://localhost:11434/api/chat',
            json={"model": self.model, "messages": self.history, "stream": False}
        )
        response.raise_for_status()
        result = response.json()
        answer = result['message']['content']
        self.history.append({"role": "assistant", "content": answer})
        return answer

# --------------------- Utility Functions --------------------- #
def to_markdown(text):
    text = text.replace('•', '  *')
    print(text)
    return Markdown(textwrap.indent(text, '> ', predicate=lambda _: True))

def convert_PDF_Text(pdf_path):
    reader = PdfReader(pdf_path)
    pdf_texts = [p.extract_text().strip() for p in reader.pages if p.extract_text()]
    print(f"Document: {pdf_path}, chunk size: {len(pdf_texts)}")
    return pdf_texts

def convert_Page_ChunkinChar(pdf_texts, chunk_size=2000, chunk_overlap=400):
    splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ". ", "? ", "! ", ", ", " "],
        chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_text('\n\n'.join(pdf_texts))
    print(f"Total chunks: {len(chunks)}")
    return chunks

def convert_Chunk_Token(text_chunks, tokens_per_chunk=512, chunk_overlap=0):
    token_splitter = SentenceTransformersTokenTextSplitter(
        model_name=sentence_transformer_model, tokens_per_chunk=tokens_per_chunk,
        chunk_overlap=chunk_overlap)
    token_chunks = []
    for t in text_chunks:
        token_chunks += token_splitter.split_text(t)
    print(f"Total token chunks: {len(token_chunks)}")
    return token_chunks

def add_meta_data(chunks, title, category, start_id):
    ids = [str(i + start_id) for i in range(len(chunks))]
    metadatas = [{'document': title, 'category': category} for _ in chunks]
    return ids, metadatas

def retrieveDocs(chroma_collection, query, n_results=5, return_only_docs=False):
    results = chroma_collection.query(query_texts=[query],
                                      include=["documents", "metadatas", 'distances'],
                                      n_results=n_results)

    if return_only_docs:
        return results['documents'][0]
    else:
        return results

def generateAnswer(RAG_LLM, chroma_collection,query,n_results=10, only_response=True):
    retrieved_documents= retrieveDocs(chroma_collection, query, 10, return_only_docs=True)
    prompt = "Soru: "+ query
    context = "\n Bağlam : "+ "\n".join(retrieved_documents)
    if not only_response:
      print("------- retreived documents -------\n")
      for i, doc in enumerate(retrieved_documents):
        print(f"Document {i+1}:")
        print(f"\tDocument Text: {doc}")
      print("------- RAG answer -------\n")
# --------------------- FAISS Functions --------------------- #
def create_or_load_faiss_index(embedding_dim=1024):
    if os.path.exists(faiss_index_path):
        index = faiss.read_index(faiss_index_path)
        with open(metadata_path, "rb") as f:
            metadatas, documents = pickle.load(f)
        print("🔄 Loaded existing FAISS index and metadata.")
    else:
        index = faiss.IndexFlatL2(embedding_dim)
        metadatas, documents = [], []
        print("🆕 Created new FAISS index.")
    return index, metadatas, documents

def add_to_faiss(index, embeddings, metadatas, documents, new_embeddings, new_metadatas, new_docs):
    index.add(new_embeddings)
    metadatas.extend(new_metadatas)
    documents.extend(new_docs)
    faiss.write_index(index, faiss_index_path)
    with open(metadata_path, "wb") as f:
        pickle.dump((metadatas, documents), f)
    print(f"✅ Added {len(new_docs)} new chunks to FAISS index ({index.ntotal} total).")
    return index, metadatas, documents

def search_faiss(index, query, embeddings_model, documents, metadatas, top_k=5):
    q_emb = embeddings_model.encode([query], convert_to_numpy=True)
    D, I = index.search(q_emb, top_k)
    results = []
    for i, idx in enumerate(I[0]):
        results.append({
            'text': documents[idx],
            'metadata': metadatas[idx],
            'distance': float(D[0][i])
        })
    return results

# --------------------- Data Loading --------------------- #
def load_multiple_pdfs_to_FAISS():
    index, metadatas, documents = create_or_load_faiss_index(embedding_model.get_sentence_embedding_dimension())
    file_names = [f for f in os.listdir(dizin) if f.endswith(".pdf")]
    for f in file_names:
        file_path = os.path.join(dizin, f)
        print(f"Processing {file_path}...")
        pdf_texts = convert_PDF_Text(file_path)
        chunks = convert_Page_ChunkinChar(pdf_texts)
        token_chunks = convert_Chunk_Token(chunks)
        ids, mdata = add_meta_data(token_chunks, f, "Bilgi İşlem", len(documents))
        embeddings = embedding_model.encode(token_chunks, convert_to_numpy=True, show_progress_bar=True)
        index, metadatas, documents = add_to_faiss(index, embeddings, metadatas, documents, embeddings, mdata, token_chunks)
    return index, metadatas, documents

# --------------------- RAG Answer Generation --------------------- #
def generateAnswer_FAISS(chat, index, query, embedding_model, documents, metadatas, top_k=5):
    retrieved = search_faiss(index, query, embedding_model, documents, metadatas, top_k)
    context = "\n\n".join([r['text'] for r in retrieved])
    print(context)
    prompt = f"Soru: {query}\n\nBağlam:\n{context}"
    answer = chat.send_message(prompt)
    display(to_markdown(answer))
    return answer

# --------------------- MAIN --------------------- #
train_or_test = int(input("Enter 1 to train, 2 to test and 3 to start ChatBot "))

if train_or_test == 1:
    if os.path.exists(faiss_index_path):
        permission = input("FAISS index exists. Delete and rebuild? (y/n): ")
        if permission.lower() == "y":
            os.remove(faiss_index_path)
            if os.path.exists(metadata_path):
                os.remove(metadata_path)
    index, metadatas, documents = load_multiple_pdfs_to_FAISS()

elif train_or_test == 2:
    index, metadatas, documents = create_or_load_faiss_index(embedding_model.get_sentence_embedding_dimension())
    system_prompt = """
    Siz Trabzon Üniversitesi için geliştirilmiş türkçe konuşan yapay zeka asistanısın.
    Rolünüz yalnızca sağlanan bağlama göre yardım sağlamaktır.

    İşte nasıl ilerleyeceğiz:
    1. Size bir soru ve ilgili metin alıntısı sağlayacağım.
    2. Göreviniz yalnızca sağlanan kısmi metinleri kullanarak soruyu cevaplamaktır.
    3. Cevap verilen bağlamda açıkça bulunmuyorsa,
    'Bilmiyorum' diye yanıtlayın.
    4. Her yanıttan sonra lütfen ayrıntılı bir açıklama sağlayın.
    Cevabınızı adım adım parçalara ayırın ve doğrudan sağlanan bağlamla ilişkilendirin.
    5. Bazen sohbet oturumuyla ilgili sorular soracağım, örneğin sohbeti özetleyeceğim veya soruyu listeleyeceğim vb. Bu tür sorular için sağlanan kısmi metinleri kullanmaya çalışmayın.
    6. Cevabı verilen soruyla aynı dilde oluşturun.
    7. Metin içerisindeki alaklı bilgileri kullanıcıya aktar

    Hazırsanız, size soruyu ve bağlamı sağlayacağım.
    
    """
    chat = OllamaChat(system_instruction=system_prompt)
    query = "yatay geçiş nasıl yapılır"
    generateAnswer_FAISS(chat, index, query, embedding_model, documents, metadatas, top_k=5)

elif train_or_test == 3:
    # Assuming you have these functions already defined:
    # create_or_load_faiss_index, embedding_model, generateAnswer_FAISS, OllamaChat

    # Load or create FAISS index
    index, metadatas, documents = create_or_load_faiss_index(
        embedding_model.get_sentence_embedding_dimension()
    )

    # Define system prompt
    system_prompt = """ Siz Trabzon Üniversitesi için geliştirilmiş türkçe konuşan yapay zeka asistanısın.
    Rolünüz yalnızca sağlanan bağlama göre yardım sağlamaktır.

    İşte nasıl ilerleyeceğiz:
    1. Size bir soru ve ilgili metin alıntısı sağlayacağım.
    2. Göreviniz yalnızca sağlanan kısmi metinleri kullanarak soruyu cevaplamaktır.
    3. Cevap verilen bağlamda açıkça bulunmuyorsa,
    'Bilmiyorum' diye yanıtlayın.
    4. Her yanıttan sonra lütfen ayrıntılı bir açıklama sağlayın.
    Cevabınızı adım adım parçalara ayırın ve doğrudan sağlanan bağlamla ilişkilendirin.
    5. Bazen sohbet oturumuyla ilgili sorular soracağım, örneğin sohbeti özetleyeceğim veya soruyu listeleyeceğim vb. Bu tür sorular için sağlanan kısmi metinleri kullanmaya çalışmayın.
    6. Cevabı verilen soruyla aynı dilde oluşturun.
    7. Metin içerisindeki alaklı bilgileri kullanıcıya aktar

    Hazırsanız, size soruyu ve bağlamı sağlayacağım.
    """
    chat = OllamaChat(system_instruction=system_prompt)


    # Function to generate answer
    def generateAnswerInterFace(question):
        return generateAnswer_FAISS(
            chat, index, question, embedding_model, documents, metadatas, top_k=5
        )


    # Build Gradio interface
    with gr.Blocks() as demo:
        gr.Markdown("### Trabzon Üniversitesi Türkçe Yapay Zeka Asistanı")

        query_txt = gr.Textbox(label="Sorunuzu buraya girin:", placeholder="Sorunuzu yazın")
        answer_txt = gr.Textbox(label="Cevap:", placeholder="Cevap burada gösterilecek", interactive=False)
        info_txt = gr.Textbox(label="Bilgilendirme", interactive=False)

        btn = gr.Button("Sorunuzu Sorun")


        # Connect button click to prediction function
        def predict(question):
            try:
                answer = generateAnswerInterFace(question)
                return answer
            except Exception as e:
                return f"Hata oluştu: {str(e)}"


        btn.click(predict, inputs=query_txt, outputs=answer_txt)

    # Launch interface, automatically opens browser on Windows
    demo.launch(debug=True, share=False, inbrowser=True)

