import streamlit as st
from PyPDF2 import PdfReader
import pandas as pd
import base64
from datetime import datetime

# LangChain core
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.prompts import PromptTemplate
from langchain.chains.question_answering import load_qa_chain

# Models / Embeddings
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_groq import ChatGroq
from langchain_community.embeddings import HuggingFaceEmbeddings

# Custom CSS for professional styling
st.markdown(
    """
    <style>
    .stApp {
        background-color: #f5f5f5;
        color: #333;
    }
    .sidebar .sidebar-content {
        background-color: #ffffff;
        padding: 20px;
        border-right: 1px solid #e0e0e0;
    }
    .stTextInput > div > div > input {
        border: 1px solid #ccc;
        border-radius: 4px;
        padding: 8px;
    }
    .stButton > button {
        background-color: #4a90e2;
        color: white;
        border: none;
        padding: 8px 16px;
        border-radius: 4px;
        cursor: pointer;
    }
    .stButton > button:hover {
        background-color: #357abd;
    }
    .chat-bubble-user {
        background-color: #e6f3ff;
        color: #333;
        padding: 10px 15px;
        border-radius: 10px 10px 0 10px;
        margin: 5px 0;
        max-width: 70%;
        display: inline-block;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .chat-bubble-ai {
        background-color: #f0f0f0;
        color: #333;
        padding: 10px 15px;
        border-radius: 10px 10px 10px 0;
        margin: 5px 0;
        max-width: 70%;
        display: inline-block;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .timestamp {
        font-size: 10px;
        color: #777;
        text-align: right;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ----------------------------
# PDF Processing
# ----------------------------
def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            if page.extract_text():
                text += page.extract_text()
    return text

def get_text_chunks(text):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=200)
    return text_splitter.split_text(text)

def get_vector_store(text_chunks, model_name, api_key=None):
    if model_name == "Google AI":
        embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=api_key)
    else:  # Groq
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_store = FAISS.from_texts(text_chunks, embedding=embeddings)
    vector_store.save_local("faiss_index")
    return vector_store

# ----------------------------
# Conversation Chain
# ----------------------------
def get_conversational_chain(model_name, api_key=None):
    prompt_template = """
    Answer the question in detail from the provided context. 
    If the answer is not in the context, just say: "Answer not available in the context."
    
    Context:\n {context}\n
    Question: \n{question}\n

    Answer:
    """
    prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])

    if model_name == "Google AI":
        model = ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0.3, google_api_key=api_key)
    else:  # Groq
        model = ChatGroq(model="gemma2-9b-it", api_key=api_key, temperature=0.3)

    chain = load_qa_chain(model, chain_type="stuff", prompt=prompt)
    return chain

# ----------------------------
# User Input Processing
# ----------------------------
def user_input(user_question, model_name, api_key, pdf_docs, conversation_history):
    if api_key is None or pdf_docs is None:
        st.warning("⚠️ Please upload PDF files and provide API key before processing.")
        return

    text_chunks = get_text_chunks(get_pdf_text(pdf_docs))
    vector_store = get_vector_store(text_chunks, model_name, api_key)

    if model_name == "Google AI":
        embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=api_key)
    else:
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    db = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
    docs = db.similarity_search(user_question)

    chain = get_conversational_chain(model_name, api_key=api_key)
    response = chain({"input_documents": docs, "question": user_question}, return_only_outputs=True)

    # Save conversation
    pdf_names = [pdf.name for pdf in pdf_docs] if pdf_docs else []
    conversation_history.append(
        (user_question, response['output_text'], model_name, datetime.now().strftime('%Y-%m-%d %H:%M:%S'), ", ".join(pdf_names))
    )

    # Chat bubbles
    st.markdown(
        f"""
        <div class="chat-bubble-user">
            <b>You:</b><br>{user_question}
            <div class="timestamp">{datetime.now().strftime('%H:%M')}</div>
        </div>
        """,
        unsafe_allow_html=True
    )
    st.markdown(
        f"""
        <div class="chat-bubble-ai">
            <b>AI ({model_name}):</b><br>{response['output_text']}
            <div class="timestamp">{datetime.now().strftime('%H:%M')}</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    # Export CSV
    if len(conversation_history) > 0:
        df = pd.DataFrame(conversation_history, columns=["Question", "Answer", "Model", "Timestamp", "PDF Name"])
        csv = df.to_csv(index=False)
        b64 = base64.b64encode(csv.encode()).decode()
        href = f'<a href="data:file/csv;base64,{b64}" download="conversation_history.csv"><button>⬇️ Download Conversation History</button></a>'
        st.sidebar.markdown(href, unsafe_allow_html=True)

# ----------------------------
# Main UI
# ----------------------------
def main():
    st.set_page_config(page_title="PDF Chatbot", page_icon="📄", layout="wide")
    st.title("📄 PDF Chatbot")
    st.caption("Interact with your PDFs using advanced AI models")

    if 'conversation_history' not in st.session_state:
        st.session_state.conversation_history = []

    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")
        model_name = st.radio("Select Model:", ("Google AI", "Groq AI"), horizontal=True)
        api_key = st.text_input("🔑 API Key", type="password")
        if model_name == "Google AI":
            st.markdown("[Get Google API Key](https://ai.google.dev/)")
        else:
            st.markdown("[Get Groq API Key](https://console.groq.com/)")
        pdf_docs = st.file_uploader("📂 Upload PDFs", accept_multiple_files=True, type="pdf")
        st.button("🗑 Reset", on_click=lambda: setattr(st.session_state, 'conversation_history', []))
        if len(st.session_state.conversation_history) > 0:
            st.markdown("### Export")
            df = pd.DataFrame(st.session_state.conversation_history, columns=["Question", "Answer", "Model", "Timestamp", "PDF Name"])
            csv = df.to_csv(index=False)
            b64 = base64.b64encode(csv.encode()).decode()
            st.markdown(f'<a href="data:file/csv;base64,{b64}" download="conversation_history.csv"><button>⬇️ Download History</button></a>', unsafe_allow_html=True)

    # Main chat area
    st.subheader("💬 Ask a Question")
    user_question = st.text_input("Enter your question about the PDFs...")
    if user_question:
        user_input(user_question, model_name, api_key, pdf_docs, st.session_state.conversation_history)

if __name__ == "__main__":
    main()