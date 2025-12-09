from langchain_classic.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
from langchain_core.documents import Document

load_dotenv()

# Create embeddings
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/text-embedding-004"
)

docs = [
Document(page_content="LangChain makes it easy to work with LLMs."),
Document(page_content="LangChain is used to build LLM based applications."),
Document(page_content="Chroma is used to store and search document embeddings."),
Document(page_content="Embeddings are vector representations of text."),
Document(page_content="MMR helps you get diverse results when doing similarity search."),
Document (page_content="LangChain supports Chroma, FAISS, Pinecone, and more."),

]

vector_store = FAISS.from_documents(
    documents=docs,
    embedding=embeddings,
)

retriever = vector_store.as_retriever(
    search_type = "mmr",
    search_kwargs = {"k":3,"lambda_mult":1}

    # "lambda_mult" = 0 -> behaves like normal vector_store retriever 
    # "lambda_mult" = 1 -> first gives similar result then also gives dissimilar result does not provide same similar result again and again
)

query = "What is langchain?"
result = retriever.invoke(query)

for i,doc in enumerate(result):
    print(f'\n--- Result {i+1}')
    print(doc.page_content)
