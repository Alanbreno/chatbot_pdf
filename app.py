import torch
import logging
import sys
import os.path
import gradio as gr
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.core.chat_engine.types import ChatMode
from llama_index.core.node_parser import SentenceSplitter

# --- Importações do LlamaIndex ---
from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    Settings,
    StorageContext,
    load_index_from_storage,
)
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from ollama import ResponseError # Importa o tipo de erro específico do Ollama

# --- Bloco de Configuração ---

# (Opcional) Ativa logs detalhados para depuração
# logging.basicConfig(stream=sys.stdout, level=logging.DEBUG)
# logging.getLogger().addHandler(logging.StreamHandler(stream=sys.stdout))

# Define os nomes dos modelos para fácil alteração
LLM_MODEL = "llama3:8b"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"--- Iniciando Chatbot de Documentos ---")
print(f"Dispositivo detectado: {DEVICE}")

# --- Bloco 1: Configuração dos Modelos (LLM e Embedding) ---

# Configura o LLM (Large Language Model) que usaremos para gerar as respostas.
# Conecta-se ao Ollama que está rodando em segundo plano.
print(f"Configurando LLM: {LLM_MODEL}")
Settings.llm = Ollama(model=LLM_MODEL, request_timeout=120.0)

# Configura o modelo de embedding para ser executado na GPU (se disponível).
# Este modelo transforma o texto dos seus PDFs em vetores numéricos.
print(f"Configurando modelo de Embedding: {EMBED_MODEL}")
Settings.embed_model = HuggingFaceEmbedding(
    model_name=EMBED_MODEL, 
    device=DEVICE
)

Settings.node_parser = SentenceSplitter(chunk_size=1024, chunk_overlap=150)

# --- Bloco 2: Carregamento e Indexação dos Documentos ---

try:
    PERSIST_DIR = "./storage" # Pasta onde o índice será salvo

    if not os.path.exists(PERSIST_DIR):
        # Se a pasta de storage não existe, carrega os documentos e cria o índice
        print("Criando novo índice a partir dos documentos...")
        documents = SimpleDirectoryReader("./data").load_data()
        # Configura o "divisor de texto"
        index = VectorStoreIndex.from_documents(documents)
        # Salva o índice no disco
        index.storage_context.persist(persist_dir=PERSIST_DIR)
        print("Índice criado e salvo.")
    else:
        # Se a pasta já existe, apenas carrega o índice que está salvo nela
        print("Carregando índice existente do disco...")
        storage_context = StorageContext.from_defaults(persist_dir=PERSIST_DIR)
        index = load_index_from_storage(storage_context)
        print("Índice carregado com sucesso.")

except Exception as e:
    print(f"\nErro ao carregar ou indexar os documentos: {e}")
    print("Verifique se a pasta 'data' existe e contém arquivos PDF.")
    sys.exit() # Encerra o script se não conseguir carregar os documentos

# --- Bloco 3: Inicialização do Chat com Interface Web ---

print("\n--- Iniciando a interface web com Gradio ---")

# Cria uma memória para o chat
memory = ChatMemoryBuffer.from_defaults(token_limit=5000)

chat_engine = index.as_chat_engine(
    chat_mode=ChatMode.CONTEXT,
    memory=memory,
    system_prompt="Você é um assistente especialista nos documentos fornecidos. Responda as perguntas do usuário com base neles.",
)

# Define a função que o Gradio vai chamar
def predict(message, chat_history):
    try:
        response = chat_engine.chat(message)
        resposta_texto = str(response)

        # Adiciona as fontes
        fontes_texto = "\n\n**Fontes Encontradas:**\n"
        for node in response.source_nodes:
            # node.metadata contém informações como nome do arquivo e página
            nome_arquivo = node.metadata.get('file_name', 'N/A')
            numero_pagina = node.metadata.get('page_label', 'N/A')
            fontes_texto += f"- Arquivo: {nome_arquivo}, Página: {numero_pagina}\n"

        # Retorna o texto da resposta + as fontes
        #print(resposta_texto + fontes_texto)
        return resposta_texto + fontes_texto
    except Exception as e:
        return f"Ocorreu um erro: {e}"

# Cria e lança a interface de chat do Gradio
gr.ChatInterface(predict, type='messages').launch(share=True) # share=True cria um link público temporário

print("--- Chat Encerrado ---")