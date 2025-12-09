from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.documents import Document

from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Create embeddings
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/text-embedding-004"
)

documents = [
Document (page_content="LangChain helps developers build LLM applications easily."),
Document (page_content="Chroma is a vector database optimized for LLM-based search."),
Document(page_content="Embeddings convert text into high-dimensional vectors."),
Document(page_content="OpenAI provides powerful embedding models."),

]

vector_store = Chroma.from_documents(
    documents=documents,
    embedding=embeddings,
    persist_directory='db_chroma',
    collection_name='my_collection'
)

retriever =  vector_store.as_retriever(search_kwargs = {"k":2})

query = "What is chroma used for?"
result = retriever.invoke(query)

for i,doc in enumerate(result):
    print(f'\n--- Result {i+1}')
    print(doc.page_content)

