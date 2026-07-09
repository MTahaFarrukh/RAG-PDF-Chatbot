import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

from dotenv import load_dotenv
load_dotenv()
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate


#SLIDE 51
#we need to store chunks in db and for that embedding is required

load_dotenv()

embedding_model = HuggingFaceEmbeddings()

#loading vector store
vectorstore = Chroma(
    persist_directory= "chroma-db",
    embedding_function=embedding_model
)

retriever = vectorstore.as_retriever(
    search_type = "mmr",
    search_kwargs = {
        "k" : 4,
        "fetch_k":10, #10 ayain gay sim search main say then un 10 main say mmr lagay ga phir 4 niklain gay
        "lambda_mult" :0.5 #0 ziyada diverse,1 km diverse
    }
)

llm = ChatMistralAI(model = "mistral-small-2506")

#prompt template
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a helpful AI assistant.

Use ONLY the provided context to answer the question.

If the answer is not present in the context,
say: "I could not find the answer in the document."
"""
        ),
        (
            "human",
            """Context:
{context}

Question:
{question}
"""
        )
    ]
)

print("Rag system created ")

print("press 0 to exit ")

while True:
    query = input("You : ")
    if query == "0":
        break 
    
    docs = retriever.invoke(query) #retrieve relevant chunk based on query

    context = "\n\n".join( #to combine documents only page content
        [doc.page_content for doc in docs]
    )
    #prompt template ki cheezain
    final_prompt = prompt.invoke({
        "context" :context,
        "question": query
    })
    
    response = llm.invoke(final_prompt)

    print(f"\n AI: {response.content}")
    
#we are using external data sources to feed LLM