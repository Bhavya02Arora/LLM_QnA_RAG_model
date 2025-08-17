import os
from dotenv import load_dotenv
from langchain.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.document_loaders.csv_loader import CSVLoader
from langchain.embeddings import HuggingFaceInstructEmbeddings
from langchain.chains import RetrievalQA

load_dotenv()
google_api_key = os.getenv("googleAIstudio")

# Initialize the Google Generative AI model
# llm = ChatGoogleGenerativeAI(google_api_key=google_api_key, model="gemini-1.5-flash", temperature=0.9, max_output_tokens=500)
# poem = llm.invoke("Write about a poem for my love for paneer tikka with rhyming lines and in 4 lines")
# print(poem.content)

# Load the CSV file containing FAQs
loader = CSVLoader(file_path='data/codebasics_faqs.csv', source_column='prompt')
data = loader.load()

# Initialize the embeddings model
embeddings = HuggingFaceInstructEmbeddings(model_name="hkunlp/instructor-large", query_instruction="Represent the query for searching relevant documents")

# Create a FAISS vector store from the loaded documents
vectordb = FAISS.from_documents(documents=data, embedding=embeddings)

# embeddings.embed_query("How to get refund for your product")

# Create a retriever from the vector store
retriever = vectordb.as_retriever()
retrieved_docs = retriever.get_relevant_documents("How to get refund for your product")
print(f"Retrieved {retrieved_docs} documents")

# RetrievalQA(llm=llm, retriever=retriever, return_source_documents=True)

