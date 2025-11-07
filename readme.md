#  RAG PDF Chatbot using Flask + FAISS

This project allows users to upload PDF files and ask questions about the content using **Retrieval Augmented Generation (RAG)**.  
It extracts text from PDFs, creates embeddings, stores them in **FAISS vector database**, and performs semantic search to answer user queries.  
Additionally, it shows **which PDF and page number** each answer came from.

---

##  Features

 Upload multiple PDFs  
 Text extraction + chunking  
 Embeddings generated using HuggingFace  
 FAISS Vector Store for fast retrieval  
 Track **Source PDF + Page Number** for every response  
 Simple Web UI built with HTML + CSS + JavaScript  
 Secure PDF handling with PyMuPDF (fitz)

---

## Tech Stack

| Component | Technology |
|----------|------------|
| Backend | Flask |
| Embeddings | HuggingFace SentenceTransformers |
| Vector DB | FAISS |
| PDF Text Extraction | PyMuPDF |
| LLM | Groq / ChatGroq / Any LLM supported by LangChain |
| Web UI | HTML, CSS, JS (Fetch API) |


