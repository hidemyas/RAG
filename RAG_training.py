import langchain
from chromadb.config import DEFAULT_TENANT, DEFAULT_DATABASE, Settings
import textwrap
from IPython.display import display
from IPython.display import Markdown
from chromadb import Client, PersistentClient
import os
import shutil
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter, SentenceTransformersTokenTextSplitter
import requests
import gradio as gr
import torch
from chromadb.utils import embedding_functions

# Check GPU availability
device = "cuda" if torch.cuda.is_available() else "cpu"


shutil.rmtree("ChromaDBData", ignore_errors=True)
#client = Client(settings={"persist_directory": "ChromaDBData"})

torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision("high")

##---------------------------------------------------------------------------------------------------##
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
            json={
                "model": self.model,
                "messages": self.history,
                "stream": False
            }
        )
        response.raise_for_status()
        result = response.json()
        answer = result['message']['content']
        self.history.append({"role": "assistant", "content": answer})
        return answer  # ✅ sadece metin dön


##---------------------------------------------------------------------------------------------------##
def create_chroma_client(collection_name, embedding_function, chromaDB_path):
    if chromaDB_path is not None:
        chroma_client = PersistentClient(path=chromaDB_path,
                                         settings=Settings(),
                                         tenant=DEFAULT_TENANT,
                                         database=DEFAULT_DATABASE, )
    else:
        chroma_client = Client()

    chroma_collection = chroma_client.get_or_create_collection(
        collection_name,
        embedding_function=embedding_function)

    return chroma_client, chroma_collection
##---------------------------------------------------------------------------------------------------##

def to_markdown(text):
    text = text.replace('•', '  *')
    return Markdown(textwrap.indent(text, '> ', predicate=lambda _: True))
##---------------------------------------------------------------------------------------------------##

def convert_PDF_Text(pdf_path):
  reader = PdfReader(pdf_path)
  pdf_texts = [p.extract_text().strip() for p in reader.pages]
  # Filter the empty strings
  pdf_texts = [text for text in pdf_texts if text]
  print("Document: ",pdf_path," chunk size: ", len(pdf_texts))
  return pdf_texts
##---------------------------------------------------------------------------------------------------##
def convert_Page_ChunkinChar(pdf_texts, chunk_size=2000, chunk_overlap=400):
    character_splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ". ", "? ", "! ", ", ", " "],
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    character_split_texts = character_splitter.split_text('\n\n'.join(pdf_texts))
    print(f"\nTotal number of chunks (chunk_size={chunk_size}): {len(character_split_texts)}")
    return character_split_texts
##---------------------------------------------------------------------------------------------------##

def convert_Chunk_Token(text_chunksinChar, sentence_transformer_model, chunk_overlap=0, tokens_per_chunk=512):
    token_splitter = SentenceTransformersTokenTextSplitter(
        chunk_overlap=chunk_overlap,
        model_name=sentence_transformer_model,
        tokens_per_chunk=tokens_per_chunk
    )

    text_chunksinTokens = []
    for text in text_chunksinChar:
        text_chunksinTokens += token_splitter.split_text(text)

    print(
        f"\nTotal number of chunks (document split by {tokens_per_chunk} tokens per chunk): {len(text_chunksinTokens)}")
    return text_chunksinTokens

##---------------------------------------------------------------------------------------------------##
def add_meta_data(text_chunksinTokens, title, category, initial_id):
    ids = [str(i + initial_id) for i in range(len(text_chunksinTokens))]
    metadata = {
        'document': title,
        'category': category
    }
    metadatas = [metadata for i in range(len(text_chunksinTokens))]
    return ids, metadatas

##---------------------------------------------------------------------------------------------------##
def retrieveDocs(chroma_collection, query, n_results=5, return_only_docs=False):
    results = chroma_collection.query(query_texts=[query],
                                      include=["documents", "metadatas", 'distances'],
                                      n_results=n_results)

    if return_only_docs:
        return results['documents'][0]
    else:
        return results

##---------------------------------------------------------------------------------------------------##
def show_results(results, return_only_docs=False):
    if return_only_docs:
        retrieved_documents = results
        if len(retrieved_documents) == 0:
            print("No results found.")
            return
        for i, doc in enumerate(retrieved_documents):
            print(f"Document {i + 1}:")
            print("\tDocument Text: ")
            display(to_markdown(doc));
    else:

        retrieved_documents = results['documents'][0]
        if len(retrieved_documents) == 0:
            print("No results found.")
            return
        retrieved_documents_metadata = results['metadatas'][0]
        retrieved_documents_distances = results['distances'][0]
        print("------- retreived documents -------\n")

        for i, doc in enumerate(retrieved_documents):
            print(f"Document {i + 1}:")
            print("\tDocument Text: ")
            display(to_markdown(doc));
            print(f"\tDocument Source: {retrieved_documents_metadata[i]['document']}")
            print(f"\tDocument Source Type: {retrieved_documents_metadata[i]['category']}")
            print(f"\tDocument Distance: {retrieved_documents_distances[i]}")

##---------------------------------------------------------------------------------------------------##
def add_document_to_collection(ids, metadatas, text_chunksinTokens, chroma_collection):
  print("Before inserting, the size of the collection: ", chroma_collection.count())
  chroma_collection.add(ids=ids, metadatas= metadatas, documents=text_chunksinTokens)
  print("After inserting, the size of the collection: ", chroma_collection.count())
  return chroma_collection
##---------------------------------------------------------------------------------------------------##
def summarize_collection(chroma_collection):
  summary = [] # Initialize summary as a list
  print("Summarizing the collection...")
  # Verify collection properties
  print(f"\t Collection name: {chroma_collection.name}")  # Access the name attribute directly
  print(f"\t Number of document chunks in collection: {chroma_collection.count()}")
  summary.append(f"Collection name: {chroma_collection.name}") # Append to the list
  summary.append(f"Number of document chunks in collection: {chroma_collection.count()}")
  # Print distinct metadata "document" for each chunk in the collection
  print("\t Distinct 'document' metadata in the collection:")
  distinct_documents = set()  # Use a set to store unique document names

  # Iterate over chunks in the collection
  for chunk_id in range(chroma_collection.count()):
      metadata = chroma_collection.get([str(chunk_id)])['metadatas'][0]  # Get metadata for the chunk
      document_name = metadata.get("document", "Unknown")  # Get document metadata; default to "Unknown" if not present
      distinct_documents.add(document_name)  # Add document name to set for uniqueness

  # Print all distinct document names
  summary.append("Documents:")
  for document_name in distinct_documents:
      print("\t ",document_name)
      summary.append(document_name) # Append to the list

  print("Collection summarization completed.")

  # Join the list elements into a single string
  summary_string = "\n ".join(summary)
  return summary_string

##-------------------------------------parameters------------------------------------------------------##
collection_name = "truChatBot"
# sentence_transformer_model="distiluse-base-multilingual-cased-v1"
# sentence_transformer_model="ytu-ce-cosmos/turkish-e5-large"
# embedding_function= embedding_functions.SentenceTransformerEmbeddingFunction(
#     model_name=sentence_transformer_model)
chromaDB_path = 'ChromaDBData'
dizin='../pdfs'
sentence_transformer_model = "ytu-ce-cosmos/turkish-e5-large"


# Create GPU-accelerated embedding function
embedding_function = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name=sentence_transformer_model,
    token= os.getenv("HF_TOKEN"),  # your HF token
)

# ⚡ Force the underlying model to run on GPU if available
try:
    from sentence_transformers import SentenceTransformer
    emb_model = SentenceTransformer(sentence_transformer_model, device=device)
    embedding_function._model = emb_model  # replace internal model with GPU version
    print("✅ SentenceTransformer moved to GPU successfully.")
except Exception as e:
    print("⚠️ Could not move SentenceTransformer to GPU:", e)

chroma_client, chroma_collection = create_chroma_client(collection_name,
                                                        embedding_function,
                                                        chromaDB_path)
'''
# Verify collection properties
print(f"Collection name: {chroma_collection.name}")
print(f"Number of documents in collection: {chroma_collection.count()}")

# List all collections in the client
print("All collections in ChromaDB client:")
for collection in chroma_client.list_collections():
    print(collection)
'''

##---------------------------------------------------------------------------------------------------##
def load_multiple_pdfs_to_ChromaDB(collection_name, sentence_transformer_model,
                                   chromaDB_path):
    collection_name = collection_name
    category = "Bilgi İşlem"
    sentence_transformer_model = sentence_transformer_model
    embedding_function = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=sentence_transformer_model)
    chroma_client, chroma_collection = create_chroma_client(collection_name, embedding_function, chromaDB_path)
    current_id = chroma_collection.count()
    file_names =  [f for f in os.listdir(dizin) if os.path.isfile(os.path.join(dizin, f))]
    for file_name in file_names:
        print(
            f"Document: {file_name} is being processed to be added to the {chroma_collection.name} {chroma_collection.count()}")
        print(f"current_id: {current_id} ")
        file_name = '../pdfs/' + file_name
        pdf_texts = convert_PDF_Text(file_name)
        text_chunksinChar = convert_Page_ChunkinChar(pdf_texts)
        # text_chunksinTokens = convert_Chunk_Token(text_chunksinChar,sentence_transformer_model)
        text_chunksinTokens = convert_Chunk_Token(
            text_chunksinChar,
            sentence_transformer_model,
            tokens_per_chunk=512  # 512 tokenlik parçalar
        )
        ids, metadatas = add_meta_data(text_chunksinTokens, file_name, category, current_id)
        current_id = current_id + len(text_chunksinTokens)
        chroma_collection = add_document_to_collection(ids, metadatas, text_chunksinTokens, chroma_collection)
        print(f"Document: {file_name} added to the collection: {chroma_collection.count()}")
    return chroma_client, chroma_collection

##------------------------------------LLM için-------------------------------------------------#
# Gemini tarzı build_chatBot fonksiyonu:
def build_chatBot(system_instruction):
    return OllamaChat(system_instruction=system_instruction)

def generate_LLM_answer(prompt, context, chat):
    print('LLM gönderilen Soru : ',prompt + context)
    return chat.send_message(prompt + context)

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
    output = generate_LLM_answer(prompt, context, RAG_LLM)

    display(to_markdown(output))
    print('\n')
    return output

# Replace with your actual function (assuming it generates an answer)
def generateAnswerInterFace(question):
    # generateAnswer(RAG_LLM, chroma_collection, queries[0],10, only_response=False)
    return generateAnswer(RAG_LLM, chroma_collection, question)

# Function to generate the info text
def get_info_text():
    return "Koleksiyon İçeriği : " + summarize_collection(chroma_collection)
    # Assuming summarize_collection returns a string



##---------------------------------------------------------------------------------------------------##
train_or_test = int(input("Enter 1 to train, 2 to test "))


if  train_or_test == 1:
    # Check if the chromadb_path exists or not. If so, delete all the files and folders in chromadb_path. But before deleting get the permission from the user.
    def delete_all_files_and_folders(chromaDB_path):
      if os.path.exists(chromaDB_path):
        print(f"The directory '{chromaDB_path}' already exists.")
        permission = input("Do you want to delete all the files and folders in this directory? (y/n): ")
        if permission == "y":
          shutil.rmtree(chromaDB_path)
          print(f"All files and folders in '{chromaDB_path}' have been deleted.")
        else:
          print("No action taken.")
      else:
        print(f"The directory '{chromaDB_path}' does not exist.")

    delete_all_files_and_folders(chromaDB_path)
    dosyalar = [f for f in os.listdir(dizin) if os.path.isfile(os.path.join(dizin, f))]

    #print(upload_multiple_files())
    chroma_client, chroma_collection = load_multiple_pdfs_to_ChromaDB(collection_name, sentence_transformer_model,
                                                                      chromaDB_path)

elif train_or_test == 2:
    query = "yatay geçiş nasıl yapılır"
    retrieved_documents = retrieveDocs(chroma_collection, query, 10)
    show_results(retrieved_documents)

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
    RAG_LLM = build_chatBot(system_prompt)
    #s = summarize_collection(chroma_collection)


    # Bu query hem ragtan gelen bağlamları LLM tarafına göndermek için

    queries =[
        "notlar nasıl hesaplanır",
        "Trabzon üniversitesi nasıl kuruldu",
        "mutlak sisteme göre harfli notlar nedir açıkla",
              "Kütüphanelerarası Ödünç Hizmetleri Servisi nedir açıkla",
              "Kütüphanelerden Yararlanacaklar ve Şartları açıkla",
              "Yapay Zeka Mühendisliği biriminde kimler var",
              "BİLİM İLETİŞİMİ OFİSİ YÖNERGESİ nedir açıkla",
              "Ofis İşleyişi, Görevler, Yetkiler ve Sorumluluklar nedir",
              "Ticaret ve diğer kazanç getirici faaliyetlerde bulunma yasağı nedir",
              "teknik hizmetler sınıfı nedir açıkla",
              "Hizmetiçi eğitim nedir",
              "Yatay geçiş nedir türkçe cevapla"
        ]

    reply = generateAnswer(RAG_LLM, chroma_collection, queries[0], 10, only_response=False)

    # Use gr.Blocks instead of gr.Interface
    with gr.Blocks() as demo:
        # Define interface components
        query_txt = gr.Textbox(label="Sorunuzu buraya girin:", placeholder="Sorunuzu yazın")
        answer_txt = gr.Textbox(label="Cevap:", placeholder="Cevap burada gösterilecek")

        # Create a button to trigger the prediction
        btn = gr.Button("Sorunuzu Sorun")


        # Define the prediction function (order changed for button placement)
        def predict(question):
            # generateAnswer(RAG_LLM, chroma_collection, queries[0],10, only_response=False)
            answer = generateAnswerInterFace(question)
            return answer


        info_txt = gr.Textbox(get_info_text(), label="Bilgilendirme")  # Add info textbox after button

        # Connect button click to prediction function
        btn.click(predict, inputs=query_txt, outputs=answer_txt)

    # Launch the interface
    demo.launch(debug=True)






















