
![alt text](<Screenshot from 2025-09-16 13-51-24.png>)
📚 RAG PDF Chatbot

An AI-powered chatbot that lets you chat with multiple PDFs. Upload your documents, ask questions, and get context-aware answers. Built with Streamlit, LangChain, and Groq API.

🚀 Features

📂 Upload and process multiple PDFs.

🔍 Extracts and chunks text for better retrieval.

🧠 Embeds PDF content into a vector database (FAISS).

💬 Conversational Q&A with context.

⚡ Powered by Groq LLMs (or Gemini / OpenAI – configurable).

🎨 Simple, customizable UI with Streamlit.

🛠️ Tech Stack

Frontend: Streamlit

Backend: Python (LangChain)

Vector Store: FAISS

LLM Providers: Groq (LLaMA, Mixtral, etc.), Gemini, OpenAI (optional)

📦 Installation
1️⃣ Clone the repo
git clone https://github.com/yourusername/rag_pdf_chatbot.git
cd rag_pdf_chatbot

2️⃣ Create a virtual environment
python -m venv venv
source venv/bin/activate   # On Linux/Mac
venv\Scripts\activate      # On Windows

3️⃣ Install dependencies
pip install -r requirements.txt

🔑 Environment Variables

Create a .env file in the root directory:

GROQ_API_KEY=your_groq_api_key
GOOGLE_API_KEY=your_gemini_api_key   # optional
OPENAI_API_KEY=your_openai_api_key   # optional


You only need to set one provider key (Groq recommended).

▶️ Run the App
streamlit run app.py


Then open the URL shown in the terminal (usually http://localhost:8501
).

📘 Usage

Upload one or more PDF documents.

Type your question in the input box.

The chatbot retrieves relevant chunks from your PDFs.

The LLM generates a contextual answer.

Example:

“Summarize section 2 of the uploaded PDF.”
“What are the main findings of the report?”

🎨 UI Customization

Edit .streamlit/config.toml to change theme:

[theme]
primaryColor = "#4CAF50"
backgroundColor = "#FFFFFF"
secondaryBackgroundColor = "#F5F5F5"
textColor = "#000000"
font = "sans serif"

⚠️ Common Issues
❌ 429 Quota Error (Gemini)

You’ve hit the free tier limits → Switch to Groq API (recommended).

❌ Model Decommissioned (Groq)

If you see llama3-70b-8192 decommissioned, switch to:

mixtral-8x7b-32768

llama-3.1-70b-versatile

llama-3.1-8b-instant

Update your app.py or frontend config with the new model.

📂 Project Structure
rag_pdf_chatbot/
│── app.py                # Main Streamlit app
│── requirements.txt       # Dependencies
│── .env                   # API keys
│── .streamlit/config.toml # UI theme
│── utils/                 # Helper functions
│── vectorstore/           # FAISS index storage
│── README.md              # Project documentation

🔮 Future Improvements

✅ Add support for Docx, TXT files.

✅ Add dark mode toggle.

✅ Deploy on Streamlit Cloud / AWS / Hugging Face Spaces.

✅ Support chat history persistence.

🤝 Contributing

Contributions are welcome!

Fork this repo

Create a feature branch

Submit a pull request 🚀

📜 License

MIT License – free to use and modify.