import os
from langchain_groq import ChatGroq
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()
# Sample documents
documents = [
    "Spring Boot is a Java framework for building REST APIs. It uses annotations like @RestController and @GetMapping.",
    "Apache Spark is a distributed computing framework for big data processing. It supports Python through PySpark.",
    "Kafka is a distributed streaming platform used for real-time data pipelines.",
    "Docker is a containerization tool that packages applications and their dependencies into containers.",
    "JWT (JSON Web Token) is used for authentication. It contains a header, payload, and signature.",
]

# Split documents
splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=20)
docs = splitter.create_documents(documents)

# Create vector store
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = Chroma.from_documents(docs, embeddings)
retriever = vectorstore.as_retriever()

# Create LLM
llm = ChatGroq(model="llama-3.1-8b-instant")

# Prompt
prompt = ChatPromptTemplate.from_template("""
Answer the question based on the context below.
Context: {context}
Question: {question}
""")

# Chain
chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# Ask question
answer = chain.invoke("How does Kafka work?")
print(f"Answer: {answer}")