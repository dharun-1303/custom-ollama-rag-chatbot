import gradio as gr
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain.chains import RetrievalQA
import tempfile
import os

# Global variable to hold the QA chain
qa_chain = None

def process_pdf_and_create_chain(pdf_file):
    global qa_chain

    try:
        # Save uploaded PDF bytes to a temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(pdf_file)
            tmp_path = tmp.name

        # Load the document
        loader = PyPDFLoader(tmp_path)
        docs = loader.load()

        # Embedding and vector store
        embeddings = OllamaEmbeddings(model="nomic-embed-text")
        db = FAISS.from_documents(docs, embeddings)

        # LLM and retrieval QA chain
        llm = ChatOllama(model="llama3")
        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=db.as_retriever()
        )

        os.remove(tmp_path)
        return "✅ PDF processed successfully! Now ask your questions below."

    except Exception as e:
        return f"❌ Failed to process PDF: {str(e)}"

def ask_question(question):
    if qa_chain is None:
        return "❌ Please upload a PDF document first."
    try:
        answer = qa_chain.run(question)
        return answer
    except Exception as e:
        return f"❌ Error while answering: {str(e)}"

# Gradio interface
with gr.Blocks() as demo:
    gr.Markdown("# 🤖 RAG Chatbot with Ollama + PDF Upload")
    
    file_input = gr.File(label="Upload PDF", type="binary")
    process_button = gr.Button("📄 Process PDF")
    status_output = gr.Textbox(label="Status")

    question_input = gr.Textbox(label="Ask a question")
    ask_button = gr.Button("💬 Ask")
    answer_output = gr.Textbox(label="Answer")

    process_button.click(fn=process_pdf_and_create_chain, inputs=[file_input], outputs=[status_output])
    ask_button.click(fn=ask_question, inputs=[question_input], outputs=[answer_output])

if __name__ == "__main__":
    demo.launch()
