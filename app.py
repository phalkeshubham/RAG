from flask import Flask, request, jsonify, render_template
import os
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
from werkzeug.utils import secure_filename
from dotenv import load_dotenv
import json

load_dotenv()
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")

PDF_FOLDER = r"D:\RAG\pdf"
VECTOR_DB_FOLDER = r"D:\RAG\vector_db"

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = PDF_FOLDER
qa_chain = None

processed_file_log = os.path.join(VECTOR_DB_FOLDER, "processed_pdfs.json")

# Ensure vector DB folder exists
os.makedirs(VECTOR_DB_FOLDER, exist_ok=True)


def load_processed_files():
    if os.path.exists(processed_file_log):
        with open(processed_file_log, "r") as f:
            return json.load(f)
    return []


def save_processed_files(processed):
    with open(processed_file_log, "w") as f:
        json.dump(processed, f)


def create_or_update_vector_db(new_docs):
    global qa_chain

    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    # If FAISS exists → load and update
    if os.path.exists(os.path.join(VECTOR_DB_FOLDER, "index.faiss")):
        vectorstore = FAISS.load_local(VECTOR_DB_FOLDER, embeddings,allow_dangerous_deserialization=True)
        vectorstore.add_documents(new_docs)
    else:
        vectorstore = FAISS.from_documents(new_docs, embeddings)

    vectorstore.save_local(VECTOR_DB_FOLDER)
    qa_chain = build_rag_chain(vectorstore)


def build_rag_chain(vectorstore):
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.2, max_tokens=500)

    prompt_template = """
    Use ONLY the context below.
    Context: {context}
    Question: {question}
    Provide a short and clear answer:
    """

    prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])

    return RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        chain_type_kwargs={"prompt": prompt},
        return_source_documents=True
    )


@app.route("/upload", methods=["POST"])
def upload_pdfs():
    if "pdf_files" not in request.files:
        return jsonify({"error": "No PDF files uploaded!"}), 400

    uploaded_files = request.files.getlist("pdf_files")
    processed_files = load_processed_files()

    new_docs = []
    for file in uploaded_files:
        filename = secure_filename(file.filename)
        file_path = os.path.join(PDF_FOLDER, filename)

        file.save(file_path)

        if filename not in processed_files:
            text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            )
            loader = PyMuPDFLoader(file_path)
            docs = loader.load()    
            docs = text_splitter.split_documents(docs)
            for d in docs:
                d.metadata["source"] = filename
                d.metadata["page"] = d.metadata.get("page", "N/A")

            new_docs.extend(docs)
            processed_files.append(filename)

    if new_docs:
        create_or_update_vector_db(new_docs)
        save_processed_files(processed_files)

    return jsonify({"message": "✅ PDFs uploaded and processed!"})


@app.route("/pdf-list", methods=["GET"])
def fetch_pdf_list():
    return jsonify({"files": os.listdir(PDF_FOLDER)})


@app.route("/delete", methods=["POST"])
def delete_pdf():
    global qa_chain

    data = request.get_json()
    filename = data.get("filename")
    file_path = os.path.join(PDF_FOLDER, filename)

    if not os.path.exists(file_path):
        return jsonify({"error": "File does not exist"}), 400

    os.remove(file_path)
    processed = load_processed_files()
    processed.remove(filename)
    save_processed_files(processed)

    # Rebuild vector DB from remaining files
    remaining_docs = []
    for file in processed:
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
        )
        loader = PyMuPDFLoader(os.path.join(PDF_FOLDER, file))
        docs = loader.load()
        docs = text_splitter.split_documents(docs)
        remaining_docs.extend(docs)

    if remaining_docs:
        create_or_update_vector_db(remaining_docs)
    else:
        qa_chain = None
        for f in os.listdir(VECTOR_DB_FOLDER):
            os.remove(os.path.join(VECTOR_DB_FOLDER, f))

    return jsonify({"message": " File deleted and embeddings updated!"})


@app.route("/ask", methods=["POST"])
def ask_question():
    global qa_chain

    if qa_chain is None:
        return jsonify({"error": "PDF data is not loaded yet!"}), 400

    data = request.get_json()
    query = data.get("query", "").strip()
    selected_pdf = data.get("pdf") or data.get("file")  # accept either key

    if not query:
        return jsonify({"error": "Query is required"}), 400

    # If a PDF is selected, set a filter on the retriever so only that PDF's chunks are searched.
    try:
        retriever = getattr(qa_chain, "retriever", None)
        if retriever is not None:
            # ensure search_kwargs exists
            if retriever.search_kwargs is None:
                retriever.search_kwargs = {}
            # set or remove filter depending on input
            if selected_pdf:
                retriever.search_kwargs["filter"] = {"source": selected_pdf}
            else:
                # remove filter if no pdf specified
                retriever.search_kwargs.pop("filter", None)
    except Exception as e:
        # don't fail the whole request if setting filter doesn't work for some reason
        print("Warning: could not set retriever filter:", e)

    # run the chain
    result = qa_chain.invoke({"query": query})

    # Extract answer and source docs if present.
    answer = None
    sources = []
    pages = []

    if isinstance(result, dict):
        answer = result.get("result") or result.get("answer") or result.get("text")
        src_docs = result.get("source_documents") or result.get("sources") or result.get("source_docs")
        if src_docs:
            for d in src_docs:
                try:
                    meta = d.metadata if hasattr(d, "metadata") else d.get("metadata", {})
                    src = meta.get("source")
                    page = meta.get("page", "N/A")
                    if src:
                        sources.append(src)
                        pages.append(str(page))
                except Exception:
                    continue
    else:
        answer = str(result)

    # deduplicate while preserving order
    def dedup_keep_order(lst):
        seen = set()
        out = []
        for x in lst:
            if x and x not in seen:
                seen.add(x)
                out.append(x)
        return out

    sources_clean = dedup_keep_order(sources)
    pages_clean = dedup_keep_order(pages)

    return jsonify({
        "answer": answer or "",
        "sources": sources_clean,
        "pages": pages_clean
    })




@app.route("/")
def home():
    return render_template("index.html")


@app.route("/pages/chat")
def chat():
    return render_template("chat.html")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)

