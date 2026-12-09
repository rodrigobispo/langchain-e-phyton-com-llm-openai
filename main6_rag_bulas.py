# Agente Farmacêutico Explicador de Bulas (RAG)
# Criando Chatbots Inteligentes com RAG (Foundation)
# Este projeto representa a evolução direta do Projeto 1, incorporando:
#   . Múltiplos documentos
#   . Chunking mais estratégico
#   . Enriquecimento com metadados
#   . Maior controle semântico e rastreabilidade


# Importa o módulo para manipulação de variáveis de ambiente
import os
import random

# Loader responsável por ler arquivos PDF
from langchain_community.document_loaders import PyPDFLoader

# Responsável por dividir textos grandes em chunks menores
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Classe que transforma texto em embeddings vetoriais
from langchain_openai import OpenAIEmbeddings

# Banco vetorial para armazenamento e busca semântica
from langchain_community.vectorstores import Chroma

# Modelo de linguagem conversacional
from langchain_openai import ChatOpenAI

# Cadeia pronta de Perguntas e Respostas com RAG
from langchain_classic.chains import RetrievalQA

from dotenv import load_dotenv


load_dotenv()

# Seleção e Organização das Bulas
# Cada bula representa um medicamento diferente. Utilizamos múltiplos PDFs como base de conhecimento.
# Lista com os caminhos dos arquivos PDF das bulas
caminhos_bulas = [
    "documentos/dipirona.pdf",
    "documentos/paracetamol.pdf"
]

# Lista que armazenará todos os documentos carregados
documentos = []

# Percorre cada bula
for caminho in caminhos_bulas:

    # Cria o loader do PDF
    loader = PyPDFLoader(caminho)

    # Carrega o conteúdo do PDF
    docs = loader.load()

    # Adiciona o nome do medicamento como metadado
    for doc in docs:
        doc.metadata["medicamento"] = caminho.split("/")[-1].replace(".pdf", "")

    # Adiciona os documentos à lista principal
    documentos.extend(docs)

# Exibe a quantidade total de páginas carregadas
print(str(len(documentos)) + " documentos")

# Extração, Limpeza e Chunking - Dividir o conteúdo das bulas em blocos menores, preservando contexto por meio de sobreposição.
# Cria o objeto responsável pelo chunking
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=600,       # Tamanho máximo de cada chunk
    chunk_overlap=150     # Sobreposição entre chunks
)

# Divide os documentos em chunks
chunks = text_splitter.split_documents(documentos)

# Quantidade total de chunks gerados
print(str(len(chunks)) + " chunks")


# Enriquecimento de chunks com Metadados
# Os metadados permitem: Filtragem, Explicabilidade, Melhor relevância na recuperação
# Percorre cada chunk para classificar semanticamente seu conteúdo
for chunk in chunks:

    # Normaliza o texto para facilitar as verificações
    texto = chunk.page_content.lower()

    # Identificação do medicamento
    if "identificação do medicamento" in texto or "composição" in texto:
        chunk.metadata["categoria"] = "identificacao"

    # Indicações terapêuticas
    elif "indicação" in texto or "para que este medicamento é indicado" in texto:
        chunk.metadata["categoria"] = "indicacao"

    # Funcionamento do medicamento
    elif "como este medicamento funciona" in texto or "ação" in texto:
        chunk.metadata["categoria"] = "como_funciona"

    # Contraindicações
    elif "contraindicação" in texto or "quando não devo usar" in texto:
        chunk.metadata["categoria"] = "contraindicacao"

    # Advertências e precauções
    elif "advertência" in texto or "precaução" in texto or "o que devo saber antes de usar" in texto:
        chunk.metadata["categoria"] = "advertencias_precaucoes"

    # Interações medicamentosas
    elif "interação" in texto or "interações medicamentosas" in texto:
        chunk.metadata["categoria"] = "interacoes"

    # Posologia e modo de uso
    elif "dose" in texto or "posologia" in texto or "como devo usar" in texto:
        chunk.metadata["categoria"] = "posologia_modo_uso"

    # Reações adversas
    elif "reações adversas" in texto or "quais os males" in texto:
        chunk.metadata["categoria"] = "reacoes_adversas"

    # Armazenamento
    elif "onde, como e por quanto tempo posso guardar" in texto or "armazenar" in texto:
        chunk.metadata["categoria"] = "armazenamento"

    # Superdosagem
    elif "quantidade maior do que a indicada" in texto or "superdosagem" in texto:
        chunk.metadata["categoria"] = "superdosagem"

    # Conteúdo geral / administrativo
    else:
        chunk.metadata["categoria"] = "geral"

# Visualizando e verificando a qualidade dos chunks
# Seleciona dois chunks aleatórios
# chunks_aleatorios = random.sample(chunks, 2)

# Imprime os metadados e um trecho do conteúdo
# for i, chunk in enumerate(chunks_aleatorios, start=1):
#     print(f"\n--- Chunk Aleatório {i} ---")
#     print(f"Metadados: {chunk.metadata}")
#     print("\nConteúdo (início):")
#     print(chunk.page_content[:300])



# Geração de Embeddings e Banco Vetorial / Criando embeddings e armazenando chunks

# Embeddings (forma correta e atual)
from langchain_openai import OpenAIEmbeddings

# Vector Store
from langchain_community.vectorstores import Chroma

# Inicializa o modelo de embeddings (forma atual)
embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small" # opcional, mas recomendado
)

# Cria o banco vetorial com os chunks
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./chroma_bulas"
)


# Configurando o sistema de recuperação e linguagem: Recuperação de Contexto (Retriever) / Integração com Pipeline RAG

# Cria o retriever para busca semântica
retriever = vectorstore.as_retriever(
    search_kwargs={"k": 4} # Número de chunks retornados
)

# Inicializa o modelo de linguagem
llm = ChatOpenAI(
    model="gpt-4o-mini",
)

# Integração com Pipeline RAG
# Cria a cadeia RAG
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=retriever,
    return_source_documents=True
)

# Testes e Validação das Respostas / Testando o sistema de recuperação com perguntas

# Pergunta de teste 1
# pergunta = "Quais são as contraindicações da dipirona?"
# pergunta = "Pacientes com hipertensão podem tomar dipirona?"
pergunta = "Qual é a posologia recomendada do paracetamol para adultos?"

# Executa a pergunta no agente RAG (forma atual)
resposta = qa_chain.invoke(pergunta)

print(f"Pergunta: {pergunta}")
print(f"\nResposta do Agente: \n{resposta['result']}")

print("\nTrechos utilizados como contexto:\n")
for i, doc in enumerate(resposta["source_documents"], start=1):
    print(f"--- Trecho {i} ---")

    # Metadados principais
    print(f"Medicamento: {doc.metadata.get('medicamento', 'N/A')}")
    print(f"Categoria: {doc.metadata.get('categoria', 'N/A')}")
    print(f"Documento: {doc.metadata.get('source', 'Documento desconhecido')}")
    print(f"Página: {doc.metadata.get('page', 'N/A')}")

    # Conteúdo recuperado
    print("\nConteúdo do chunk:")
    print(doc.page_content)
    print("\n" + "="*50)
