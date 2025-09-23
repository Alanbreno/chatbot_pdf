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

# --- Bloco 2: Carregamento e Indexação (VERSÃO DE DEPURAÇÃO INTENSIVA) ---
PERSIST_DIR = "./storage" # Pasta onde o índice será salvo
if not os.path.exists(PERSIST_DIR):
    try:
        # Carrega os PDFs da pasta 'data', mas ainda não processa.
        print("Carregando documentos da pasta 'data'...")
        documents = SimpleDirectoryReader("./data").load_data()
        print(f"Documentos carregados: {len(documents)} páginas encontradas.")

        valid_documents = []
        for i, doc in enumerate(documents):
            try:
                # 1. Filtro de Validade (o mesmo de antes)
                if isinstance(doc.text, str) and doc.text.strip():
                    # 2. Teste de Embedding Individual
                    # Tentamos criar o embedding apenas para esta página.
                    # Se falhar, saberemos exatamente qual é.
                    Settings.embed_model.get_text_embedding(doc.text) 
                    
                    # Se passou nos testes, adicionamos à lista de documentos válidos
                    valid_documents.append(doc)
                else:
                    # Esta parte é para a contagem de páginas ignoradas
                    pass

            except Exception as e:
                # Se qualquer etapa falhar, o erro será capturado aqui!
                file_name = doc.metadata.get('file_name', 'N/A')
                page_label = doc.metadata.get('page_label', 'N/A')
                print("\n" + "="*50)
                print(f"ERRO CRÍTICO: Falha ao processar a página {page_label} do arquivo: {file_name}")
                print(f"Tipo de Conteúdo: {type(doc.text)}")
                print(f"Erro específico: {e}")
                print("="*50 + "\n")
                # Pula para a próxima página em vez de quebrar o programa
                continue 

        original_count = len(documents)
        filtered_count = len(valid_documents)

        if original_count > filtered_count:
            print(f"AVISO: {original_count - filtered_count} páginas foram ignoradas ou falharam no processamento.")

        if not valid_documents:
            raise ValueError("Nenhum documento com texto válido foi encontrado.")

        print("Criando o índice vetorial com as páginas válidas...")
        index = VectorStoreIndex.from_documents(valid_documents)
        index.storage_context.persist(persist_dir=PERSIST_DIR)
        print("Índice criado e salvo com sucesso.")

    except Exception as e:
        print(f"\nErro no bloco de carregamento: {e}")
        sys.exit()
        
else:
    # Se a pasta já existe, apenas carrega o índice que está salvo nela
    print("Carregando índice existente do disco...")
    storage_context = StorageContext.from_defaults(persist_dir=PERSIST_DIR)
    index = load_index_from_storage(storage_context)
    print("Índice carregado com sucesso.")

# --- Bloco 3: Inicialização do Chat com Interface Web ---

print("\n--- Iniciando a interface web com Gradio ---")

# Cria uma memória para o chat
memory = ChatMemoryBuffer.from_defaults(token_limit=5000)

chat_engine = index.as_chat_engine(
    chat_mode=ChatMode.CONTEXT,
    memory=memory,
    system_prompt="Você é um assistente especialista nos documentos fornecidos. Os textos de alguns documentos estão em Inglês, Responda as perguntas do usuário com base em todos os documentos. Responda sempre em português.",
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