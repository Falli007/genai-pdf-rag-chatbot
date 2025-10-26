# 🤖 Multi-PDF RAG Chatbot on Web Scraped Data

![alt text](image.png)

> An intelligent conversational system that allows users to chat with multiple PDF documents using **LangChain**, **FAISS**, **Flask**, and **OpenAI GPT-4**.  
> Designed and developed by **Fred** — specializing in Data, AI, Power BI, and Data Engineering.

---

## 🧠 Project Overview

This project implements a **Retrieval-Augmented Generation (RAG) chatbot** that enables natural language conversations with information extracted from multiple PDFs.  
It reads, embeds, and indexes documents using **FAISS**, then retrieves relevant passages to answer user queries through **OpenAI’s GPT-4 model**.

The system automatically detects when new or modified PDFs are added to the `static/` folder and **refreshes the FAISS index dynamically**, ensuring all answers are always based on the latest data.

---

## 🚀 Key Features

- 🧩 **Multi-PDF Support** – Query multiple documents at once.  
- ⚙️ **Automatic FAISS Index Refresh** – Rebuilds embeddings when new PDFs are added or updated.  
- 💬 **Contextual Chat Memory** – Maintains session-based conversation context using LangChain’s message history.  
- ⚡ **Fast Local Vector Search** – Uses FAISS for efficient semantic similarity retrieval.  
- 🧠 **GPT-4 Powered** – Provides concise, human-like, context-aware responses.  
- 🌐 **Flask Web Interface** – Clean, responsive UI for real-time interaction.  

---

## 📸 Example Output

Here’s a snapshot of the working interface:

![alt text](image-1.png)

---

### 🗨️ Example Queries

Once the app is running, try asking:

- “What is Econocom?”  
- “What does Econocom mean by responsibility?”  
- “What makes Econocom different from other companies?”  
- “Explain the concept of boldness.”  
- “What are Econocom’s social impact goals?”  
- “Summarize the ‘strategic and responsible’ document.”  

---

## ⚙️ Architecture & Workflow

The chatbot follows a **retrieval-augmented generation (RAG)** pipeline:

1. **Load Documents**  
   PDF files from the `/static` directory are parsed using `PyPDFLoader`.

2. **Split Text into Chunks**  
   Large documents are divided into smaller overlapping segments using `RecursiveCharacterTextSplitter`.

3. **Generate Embeddings**  
   Text chunks are embedded via `OpenAIEmbeddings` and stored in a FAISS vector database.

4. **Auto-Refresh Logic**  
   When a new or updated PDF is detected, the system automatically regenerates the embeddings and updates the FAISS index.

5. **Question Answering**  
   When a query is submitted, FAISS retrieves semantically similar chunks. GPT-4 synthesizes an answer using that retrieved context.

6. **Interactive Chat**  
   Flask provides a simple, responsive web interface that displays chat history and results dynamically.

---

## 🧩 Core Components

| Component | Description |
|------------|-------------|
| **LangChain** | Framework for chaining retrieval + generation logic |
| **FAISS** | Vector store for semantic similarity search |
| **OpenAI GPT-4** | LLM for generating intelligent answers |
| **Flask** | Backend framework for the web interface |
| **PyPDFLoader** | Extracts text content from PDF documents |

---

## 📂 Project Structure



## 📁 Project Structure

Gen AI PDF RAG Chatbot on Web Scrapped Data/
│
├── app.py # Flask application logic
├── prompts.py # Custom system prompts for RAG behavior
├── requirements.txt # Dependencies
├── .env # Environment file with API key
│
├── /static/ # Folder containing PDF documents
│ ├── boldness.pdf
│ ├── responsibility.pdf
│ ├── strategic-and-responsible.pdf
│ └── ...
│
├── /faiss/ # Generated vector database (created on first run)
│ ├── index.faiss
│ └── index.pkl
│
└── /templates/ # Flask front-end templates
├── home.html
└── chat.html


Architecture:

![alt text](image-2.png)


Example Questions

Once the chatbot is running, you can ask:

“What is Econocom?”

“What does Econocom mean by responsibility?”

“What makes Econocom different from other companies?”

“How does Econocom define innovation?”

“Summarize the concept of solidarity.”

“What is discussed in the ‘boldness’ document?”

📊 Example Output

Q: What is Econocom?
A: Econocom is a company that designs and develops comprehensive, sustainable, and circular digital solutions for private and public organisations. It operates based on a strategic plan called One Econocom, emphasizing unity, cohesion, and collective growth.

Q: What does Econocom mean by responsibility?
A: Responsibility is a cornerstone of Econocom’s strategy and culture. It represents a commitment to fair, sustainable practices that benefit as many people as possible, guided by principles of usefulness and accessibility.

