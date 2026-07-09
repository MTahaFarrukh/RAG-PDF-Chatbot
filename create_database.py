#alag say file bana li taakeey baar baar chroma-db create na ho

#SLIDE 50
#load pdf
#split into chunks
#create embedding
#store into chroma


from langchain_community.document_loaders import PyPDFLoader #for txt use TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from dotenv import load_dotenv

load_dotenv()

data = PyPDFLoader("document loaders/deeplearning.pdf")
docs = data.load()

#chunking
splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1000,
    chunk_overlap = 200
)
chunks = splitter.split_documents(docs)

embeddings = HuggingFaceEmbeddings(model_name = "sentence-transformers/all-mpnet-base-v2")

vectorstore = Chroma.from_documents(
    documents = chunks,
    embedding= embeddings,
    persist_directory= "chroma-db"
)