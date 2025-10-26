"""
Author: Fred 
Project: Intelligent PDF Q&A System using LangChain, FAISS, and Flask
Python Version: 3.9.x
Date: 2025
--------------------------------------------------------------
Description:
------------
This Flask web app allows users to chat with their PDF documents intelligently.
It uses:
- LangChain for orchestration and LLM pipeline building.
- OpenAI’s GPT-4 model for intelligent Q&A generation.
- FAISS as a vector store for semantic search and document retrieval.
- Python-docx and Flask for the front-end and backend structure.

Workflow:
---------
1. Load PDF files from the 'static' directory.
2. Split PDF text into smaller overlapping chunks.
3. Embed text chunks using OpenAI embeddings and store them locally in FAISS.
4. Retrieve the most relevant chunks per user question.
5. Pass retrieved chunks to GPT-4 for contextual, source-aware answers.
6. Maintain chat history for continuous context in a single session.

Note:
-----
This version is optimized for Python 3.9 compatibility and production stability.
"""

# ------------------------------------------------------------
# Imports
# ------------------------------------------------------------
from dotenv import load_dotenv
from flask import Flask, render_template, request
import os

# LangChain Core Components
# from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_openai import ChatOpenAI, OpenAIEmbeddings  # ChatOpenAI → connects LangChain to OpenAI’s GPT models (GPT-4, GPT-3.5 etc.) # OpenAIEmbeddings → generates numeric vector embeddings for text chunks, used by F
from langchain.prompts import PromptTemplate   # PromptTemplate → defines structured input prompts for LLMs (optional customization)
from langchain.text_splitter import RecursiveCharacterTextSplitter   # RecursiveCharacterTextSplitter → splits large text into smaller overlapping chunks for better embedding and retrieval
from langchain.chains import RetrievalQA         # RetrievalQA → chain that combines retrieval of relevant documents with LLM question answering
from langchain_community.vectorstores import FAISS   # FAISS → Facebook AI Similarity Search, a vector database for efficient similarity search on embeddings
from langchain.schema import Document                 # Document → standard LangChain document object with text and metadata

# Chat memory and RAG utilities
from langchain_community.chat_message_histories import ChatMessageHistory   # ChatMessageHistory → manages chat history for conversational context
from langchain.prompts.chat import ChatPromptTemplate, MessagesPlaceholder   # ChatPromptTemplate → structures chat-based prompts for LLMs # MessagesPlaceholder → placeholder for inserting chat history into prompts
from langchain.chains.combine_documents import create_stuff_documents_chain  # create_stuff_documents_chain → creates a chain that stuffs retrieved documents into the prompt for LLM processing
from langchain.chains import create_retrieval_chain                     # create_retrieval_chain → constructs a retrieval-augmented generation chain
from langchain.chains.history_aware_retriever import create_history_aware_retriever  # create_history_aware_retriever → builds a retriever that considers chat history for context
from langchain_core.runnables.history import RunnableWithMessageHistory    # RunnableWithMessageHistory → adds message history handling to runnable chains


# Custom prompts (user-defined)
from prompts import qa_system_prompt, contextualize_q_system_prompt   # Import custom prompt templates

from dotenv import load_dotenv
import os

import shutil
import time

# ------------------------------------------------------------
# Environment Configuration
# ------------------------------------------------------------
load_dotenv()  # Load environment variables from .env file

# Retrieve the key
openai_key = os.getenv("OPENAI_API_KEY")

# ------------------------------------------------------------
# Global Variables and Flask App Initialization
# ------------------------------------------------------------
chat_history = []             # Holds sequential question/answer history
conversation_store = {}       # Stores per-session chat memory
FAISS_PATH = "faiss"          # Folder for FAISS index files
llm = ChatOpenAI(model="gpt-4", temperature=0)  # GPT-4 model (deterministic)
app = Flask(__name__)         # Flask app initialization


# ------------------------------------------------------------
# Chat Session Management
# ------------------------------------------------------------
from typing import Dict
def get_session_history(session_id):
    """
    Retrieve or initialize a chat history for the current session.

    Args:
        session_id (str): Unique session identifier.

    Returns:
        ChatMessageHistory: Session's chat message history.
    """
    if session_id not in conversation_store:
        print("Creating new conversation store for session:", session_id)
        conversation_store[session_id] = ChatMessageHistory()

    return conversation_store[session_id]


# ------------------------------------------------------------
# PDF Loading and Text Chunking
# ------------------------------------------------------------
def get_document_loader():
    """
    Load PDF documents from the 'static' directory using LangChain's DirectoryLoader.

    Returns:
        List[Document]: A list of Document objects representing the PDF content.
    """
    from langchain.document_loaders import DirectoryLoader, PyPDFLoader
    loader = DirectoryLoader(
        'static',                 # Folder containing PDFs is called static
        glob="**/*.pdf",          # Match all PDF files in nested folders
        show_progress=True,
        loader_cls=PyPDFLoader    # Class used for reading PDF files
    )
    docs = loader.load()
    return docs


def get_text_chunks(documents):
    """
    Split loaded documents into smaller text chunks for embedding.

    Args:
        documents (List[Document]): Loaded PDF documents.

    Returns:
        List[Document]: Smaller overlapping text chunks.
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,   # Each chunk has ~1000 characters
        chunk_overlap=200, # Overlap between chunks for context
        length_function=len
    )
    chunks = text_splitter.split_documents(documents)
    return chunks


# ------------------------------------------------------------
# FAISS Embedding and Vector Index Handling
# ------------------------------------------------------------

# ------------------------------------------------------------
# FAISS Embedding and Vector Index Handling (with Auto-Refresh)
# ------------------------------------------------------------
import json
import time
import shutil

PDF_DIR = "static"  # Folder where your PDFs are stored
METADATA_FILE = os.path.join(FAISS_PATH, "index_metadata.json")

def has_new_pdfs():
    """
    Check if new or modified PDF files are detected in the 'static' folder.
    Compares current file modification timestamps to previously saved metadata.
    Returns (refresh_needed, current_metadata).
    """
    current_files = {}

    # Record each PDF and its last modified time
    for file in os.listdir(PDF_DIR):
        if file.endswith(".pdf"):
            file_path = os.path.join(PDF_DIR, file)
            current_files[file] = os.path.getmtime(file_path)

    # If no metadata exists yet → this is the first run
    if not os.path.exists(METADATA_FILE):
        print("🆕 No FAISS metadata found. A new index will be created.")
        return True, current_files

    # Load the previously saved file metadata
    with open(METADATA_FILE, "r") as f:
        old_files = json.load(f)

    # Compare old vs new file lists or timestamps
    if current_files != old_files:
        print("🔁 Detected new or updated PDFs. Rebuilding FAISS index...")
        return True, current_files

    print("✅ No new or modified PDFs detected. Using existing FAISS index.")
    return False, current_files


def get_embeddings():
    """
    Create or refresh the FAISS vector index automatically when new PDFs are added.
    - Checks for updated files in 'static'
    - Only rebuilds embeddings if changes are detected
    - Saves both FAISS index and metadata for tracking
    """

    # Define FAISS storage path
    path = os.path.join(os.getcwd(), FAISS_PATH)
    os.makedirs(path, exist_ok=True)

    # Check for new or updated PDFs
    refresh_needed, current_files = has_new_pdfs()

    index_file = os.path.join(path, "index.faiss")
    meta_file = os.path.join(path, "index.pkl")

    # Case 1: Existing FAISS files present and no new PDFs → just load them
    if os.path.exists(index_file) and os.path.exists(meta_file) and not refresh_needed:
        print(f"📂 Loading existing FAISS index from {path} ...")
        db = FAISS.load_local(path, OpenAIEmbeddings(), allow_dangerous_deserialization=True)
        return db

    # Case 2: Rebuild required (either missing index or new PDFs)
    if refresh_needed or not (os.path.exists(index_file) and os.path.exists(meta_file)):
        print("⚙️ Building or updating FAISS index...")

        # Remove the old FAISS directory if needed
        if os.path.exists(path):
            shutil.rmtree(path)
        os.makedirs(path, exist_ok=True)

        # Load and process the PDFs
        print("📄 Loading PDFs from 'static' folder...")
        documents = get_document_loader()

        if not documents:
            raise FileNotFoundError("❌ No PDF documents found in 'static'. Please add PDFs first.")

        print(f"✅ Loaded {len(documents)} PDF(s). Splitting text into chunks...")
        chunks = get_text_chunks(documents)
        print(f"🧩 Created {len(chunks)} text chunks from PDFs.")

        # Generate embeddings and create FAISS index
        print("🧠 Generating embeddings with OpenAI (this might take a few minutes)...")
        db = FAISS.from_documents(chunks, OpenAIEmbeddings())
        db.save_local(path)

        # Save updated metadata
        with open(METADATA_FILE, "w") as f:
            json.dump(current_files, f)

        print(f"💾 FAISS index updated and metadata saved to {path}.")
        return db


def get_retriever():
    """
    Generate a retriever interface from the FAISS database.

    Returns:
        BaseRetriever: LangChain retriever object for semantic search.
    """
    db = get_embeddings()
    retriever = db.as_retriever()
    return retriever


# ------------------------------------------------------------
# LLM Response Processing and Chain Setup
# ------------------------------------------------------------
def process_llm_response(chain, question):
    """
    Execute the RetrievalQA chain and extract the model's response,
    including document sources and page numbers.

    Args:
        chain: LangChain RetrievalQA chain.
        question (str): The user's question.

    Returns:
        tuple: (answer_text, source_document, page_number)
    """
    llm_response = chain(question)

    print("🔍 Retrieved Sources:")
    for i, source in enumerate(llm_response['source_documents']):
        result = llm_response['result']
        source_doc = source.metadata.get('source', 'Unknown Source')
        page_number = source.metadata.get('page', '?')
        print(f"Page {page_number} from {source_doc}")
        return result, source_doc, page_number


def get_chain():
    """
    Create a basic RetrievalQA chain with GPT-4 and FAISS retriever.

    Returns:
        RetrievalQA: Configured Retrieval QA chain.
    """
    retriever = get_retriever()
    chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",  # Concatenate all retrieved chunks as context
        retriever=retriever,
        return_source_documents=True
    )
    return chain


# ------------------------------------------------------------
# Flask Routes and Web Logic
# ------------------------------------------------------------
@app.route('/')
def index():
    """
    Home route — renders the landing page.
    """
    return render_template('home.html')


@app.route('/chat', methods=['GET', 'POST'])
def document_display():
    """
    Chat interface route:
    - GET → loads the empty chat interface.
    - POST → processes user question, retrieves relevant document content,
             generates LLM-based answers, and maintains chat history.

    The pipeline used here:
    1. Build a history-aware retriever.
    2. Construct a contextual prompt for retrieval-augmented generation (RAG).
    3. Invoke GPT-4 through LangChain with document context.
    4. Render conversation dynamically in the UI.
    """
    if request.method == 'GET':
        return render_template('chat.html')

    # Retrieve user question from HTML form
    question = request.form['question']

    # Get document retriever
    retriever = get_retriever()

    # Create a contextual retriever using chat history
    contextualize_q_prompt = ChatPromptTemplate.from_messages([
        ("system", contextualize_q_system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}")
    ])
    history_aware_retriever = create_history_aware_retriever(
        llm, retriever, contextualize_q_prompt
    )

    # Define the QA system prompt for GPT-4
    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", qa_system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}")
    ])

    # Combine everything into a Retrieval-Augmented Generation (RAG) chain
    question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
    rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)

    # Add message persistence so history carries through the session
    conversational_rag_chain = RunnableWithMessageHistory(
        rag_chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="chat_history",
        output_messages_key="answer"
    )

    # Hardcoded session ID for demo; in production, generate dynamic session IDs
    response = conversational_rag_chain.invoke(
        {"input": question},
        config={"configurable": {"session_id": "abc123"}}
    )

    # Store Q&A in session history
    chat_history.append(question)
    chat_history.append(response['answer'])

    # Render updated chat history on the page
    return render_template('chat.html', chat_history=chat_history)


# ------------------------------------------------------------
# Flask Application Entry Point
# ------------------------------------------------------------
if __name__ == "__main__":
    # Run Flask app in debug mode for local development
    app.run(debug=True)
