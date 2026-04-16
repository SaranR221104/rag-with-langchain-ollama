# rag.py

# pip install langchain langchain-community langchain-ollama chromadb pypdf

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# LOAD PDFs

pdf_paths = [
    r"C:\Users\Saran\OneDrive\Documents\Desktop\nunnari workshop\rag\Kalam.pdf",
    r"C:\Users\Saran\OneDrive\Documents\Desktop\nunnari workshop\rag\Naidu.pdf"
]

all_pages = []

for path in pdf_paths:
    loader = PyPDFLoader(path)
    pages = loader.load()
    all_pages.extend(pages)

print(f"Loaded {len(all_pages)} pages")

# SPLIT INTO CHUNKS

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
)

chunks = splitter.split_documents(all_pages)

print(f"Created {len(chunks)} chunks")

# CHROMA VECTOR STORE

embedding_model = OllamaEmbeddings(model="nomic-embed-text")

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    persist_directory="./chroma_db"
)

print("ChromaDB vector store created")


# RETRIEVER

retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# RAG CHAIN

llm = ChatOllama(model="qwen2.5:1.5b", temperature=0.7)

prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a helpful assistant. Answer ONLY using the provided context. "
     "If not found, say 'I don't have enough information.'"),
    ("human",
     "Context:\n{context}\n\nQuestion: {question}")
])

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

print("\nRAG system ready!")

# USER INPUT LOOP

while True:
    question = input("\nAsk a question (or type 'exit'): ")

    if question.lower() == "exit":
        break

    print("\n" + "=" * 60)
    print(f"Question: {question}")
    print("=" * 60)

    # Retrieve relevant chunks
    retrieved_docs = retriever.invoke(question)

    print("\n📄 Retrieved Chunks:\n")
    for i, doc in enumerate(retrieved_docs):
        print(f"[{i+1}]")
        print(doc.page_content[:300])
        print()

    # Generate answer using RAG
    answer = rag_chain.invoke(question)

    print("🤖 Answer:\n")
    print(answer)