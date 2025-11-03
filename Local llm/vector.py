from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
import os
import pandas as pd


df = pd.read_csv("top10_pak_it_companies.csv")
embeddings = OllamaEmbeddings(model="mxbai-embed-large")

db_location = "./chrome_langchain_db"
add_documents = not os.path.exists(db_location)

if add_documents:
    documents = []
    ids = []

    for i, row in df.iterrows():
        document = Document(
            page_content=(
                f"Company Name: {row['Company Name']}\n"
                f"Headquarters: {row['Headquarters City']}\n"
                f"Year Founded: {row['Year Founded']}\n"
                f"Services: {row['Services / Specialization']}\n"
                f"Top Product: {row['Top Product / Solution']}\n"
                f"Employee Count: {row['Employee Count']}\n"
                f"Revenue: {row['Revenue / Market Cap']}"
            ),
            metadata={
                "company": row['Company Name'],
                "city": row['Headquarters City'],
                "year": row['Year Founded']
            }
        )
        ids.append(str(i))
        documents.append(document)

vector_store = Chroma(
    collection_name="pak_it_companies",
    persist_directory=db_location,
    embedding_function=embeddings
)

if add_documents:
    vector_store.add_documents(documents=documents, ids=ids)

retriever = vector_store.as_retriever(search_kwargs={"k": 5})

