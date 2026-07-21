import os
import torch
import logging
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

conversation_retrieval_chain = None
chat_history = []
llm_hub = None
embeddings = None

def init_llm():
    global llm_hub, embeddings
    logger.info("Initializing Groq LLM and embeddings...")

    llm_hub = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0.1,
        max_tokens=256
    )
    logger.debug("ChatGroq initialized: %s", llm_hub)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": DEVICE}
    )
    logger.debug("Embeddings initialized with device: %s", DEVICE)

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

def process_document(document_path):
    global conversation_retrieval_chain
    logger.info("Loading document from path: %s", document_path)

    loader = PyPDFLoader(document_path)
    documents = loader.load()
    logger.debug("Loaded %d document(s)", len(documents))

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1024, chunk_overlap=64)
    texts = text_splitter.split_documents(documents)
    logger.debug("Document split into %d text chunks", len(texts))

    logger.info("Initializing Chroma vector store from documents...")
    db = Chroma.from_documents(texts, embedding=embeddings)
    retriever = db.as_retriever(search_type="mmr", search_kwargs={'k': 6, 'lambda_mult': 0.25})
    logger.debug("Chroma vector store initialized.")

    prompt = ChatPromptTemplate.from_template(
        "Answer the question based only on the following context:\n\n{context}\n\nQuestion: {question}"
    )

    conversation_retrieval_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm_hub
        | StrOutputParser()
    )
    logger.info("Retrieval chain created successfully.")

def process_prompt(prompt):
    global conversation_retrieval_chain, chat_history
    logger.info("Processing prompt: %s", prompt)

    answer = conversation_retrieval_chain.invoke(prompt)
    logger.debug("Model response: %s", answer)

    chat_history.append((prompt, answer))
    logger.debug("Chat history updated. Total exchanges: %d", len(chat_history))

    return answer

init_llm()
logger.info("LLM and embeddings initialization complete.")