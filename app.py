# Step 1: Import required libraries for documents, embeddings, vector store, prompting, and output parsing.
from rich import print
from langchain_core.documents import Document
from langchain_ollama import ChatOllama
from langchain_community.vectorstores import Chroma
from langchain_community import embeddings
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.prompts import ChatPromptTemplate

# Step 2: Initialize the local Ollama chat model.
local_llm = ChatOllama(model="langchain-ollama")

# Step 3: Build a simple RAG pipeline from chunks and a Chroma collection.
def Rag(chunks, collection_name):
    # Step 3.1: Store chunk documents in Chroma with Ollama embeddings.
    vectorstore = Chroma.from_documents(
        documents = chunks,
        collection_name = collection_name,
        embedding=embeddings.OllamaEmbeddings(model="langchain-ollama")
    )
    # Step 3.2: Create a retriever to fetch relevant context.
    retriver = vectorstore.as_retriever()

    # Step 3.3: Define the prompt template used by the model.
    prompt_template = """Answer the question based only on the following context:
    {context}
    Question: {question}
    """

    # Step 3.4: Convert the plain template string into a LangChain prompt object.
    prompt = ChatPromptTemplate.from_template(prompt_template)

    # Step 3.5: Compose the end-to-end chain: retrieve -> prompt -> LLM -> string output.
    chain = (
        {
            "context": retriver, 
            "question": RunnablePassthrough()    
        }
        | prompt
        | local_llm
        | StrOutputParser()
    )

    # Step 3.6: Ask a sample question and print the result.
    result = chain.invoke("What is the use of Text Splitting?")
    print(result)

# Step 4: Start the manual text splitting demo.
print('### Character Text Splitter ###')

text = "Text splitting in LangChain is a critical feature that facilitates the division of large texts into smaller, manageable segments. "

# Step 4.1: Create fixed-size chunks manually.
chunks = []
chunk_size = 35 # 
for i in range(0, len(text), chunk_size):
    chunk = text[i:i+chunk_size]
    chunks.append(Document(page_content=chunk, metadata={"source": "local"}))

# Step 4.2: Keep a documents reference for later RAG usage and print the chunks.
documents = chunks
print(documents)

#### Automatic Text Splitter ...  

from langchain_text_splitters import CharacterTextSplitter

# Step 5: Configure automatic character-based text splitting.
text_splitter = CharacterTextSplitter(chunk_size=35, chunk_overlap=0, strip_whitespace=False)
documents = text_splitter.create_documents([text])
print(documents)

