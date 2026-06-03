import sqlite3
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv

load_dotenv()

DB_PATH = "dados_paciente/paciente_1.db"

def load_documents_from_sqlite():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("SELECT content FROM documents")
    rows = cursor.fetchall()
    conn.close()

    return [Document(page_content=row[0]) for row in rows]

def build_vector_store(documents):
    embeddings = OpenAIEmbeddings()
    return FAISS.from_documents(documents, embeddings)

docs = load_documents_from_sqlite()
vectorstore = build_vector_store(docs)

def rag_query(question):
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    docs = retriever.invoke(question)

    context = "\n\n".join([d.page_content for d in docs])

    return context



    
