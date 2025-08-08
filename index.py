from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings  # ✅ updated
from langchain_community.vectorstores import FAISS  # ✅ updated
from langchain_community.chat_models import ChatOllama
from langchain.chains import RetrievalQA
from langchain_community.chat_models import ChatOllama
from langchain_ollama import OllamaEmbeddings

# ✅ Fixed path
pdf_path = "data/example.pdf"
loader = PyPDFLoader(pdf_path)
documents = loader.load()

splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
docs = splitter.split_documents(documents)

# ✅ Make sure you've pulled the model below before running
embedding = OllamaEmbeddings(model="llama3")  # or "mistral", "phi", etc.
db = FAISS.from_documents(docs, embedding)
db.save_local("faiss_store")

vectorstore = FAISS.load_local("faiss_store", embedding, allow_dangerous_deserialization=True)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

llm = ChatOllama(model="llama3", temperature=0.2)
qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever, return_source_documents=True)

print("\n🤖 Ask a question (type 'exit' to quit):")
while True:
    query = input("You: ")
    if query.lower() == "exit":
        break
    result = qa_chain(query)
    print("\nAnswer:", result["result"])

    # index.py
qa_chain = RetrievalQA.from_chain_type(...)

# Add this at the bottom of your file if not already:
__all__ = ["qa_chain"]
