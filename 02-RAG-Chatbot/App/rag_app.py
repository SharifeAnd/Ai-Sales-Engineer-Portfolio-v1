# ------------------------------
# IMPORT LIBRARIES
# ------------------------------

import os  # lets us access environment variables like the API key
import streamlit as st  # Streamlit for building a simple UI
from openai import OpenAI  # for calling OpenAI models

from langchain.text_splitter import RecursiveCharacterTextSplitter
# splits documents into smaller chunks (important for embeddings)

from langchain_community.document_loaders import PyPDFLoader
# loads PDF files into text format

from langchain_community.vectorstores import Chroma
# vector database to store embeddings locally

from langchain.embeddings import OpenAIEmbeddings
# OpenAI’s text-embedding models

from langchain.chains import RetrievalQA
# builds a Retrieval-Augmented Generation pipeline


# ------------------------------
# INITIAL SETUP
# ------------------------------

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
# create an OpenAI client using your API key

st.title("📄 AI RAG Chatbot")
# UI title for your Streamlit app


# ------------------------------
# PDF UPLOAD SECTION
# ------------------------------

uploaded_file = st.file_uploader("Upload a PDF to create a chatbot:", type="pdf")
# lets user upload a PDF file

if uploaded_file:
    pdf_path = "uploaded.pdf"
    # temporary name for the uploaded PDF

    with open(pdf_path, "wb") as f:
        f.write(uploaded_file.read())
        # save uploaded file to disk

    st.success("PDF uploaded successfully!")


    # ------------------------------
    # LOAD AND SPLIT PDF INTO CHUNKS
    # ------------------------------

    loader = PyPDFLoader(pdf_path)          # load the PDF
    pages = loader.load()                   # extract text from PDF pages

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,                     # each chunk is max 500 characters
        chunk_overlap=50                    # overlap ensures context continuity
    )
    chunks = splitter.split_documents(pages)
    # turn PDF pages into structured text chunks

    st.write(f"Chunks created: {len(chunks)}")
    # show how many chunks were generated


    # ------------------------------
    # CREATE VECTOR DATABASE
    # ------------------------------

    embeddings = OpenAIEmbeddings()
    # model that converts text into numeric embeddings

    vector_db = Chroma.from_documents(
        chunks, embeddings
    )
    # store all chunk embeddings inside Chroma vector DB

    retriever = vector_db.as_retriever(search_kwargs={"k": 3})
    # retrieve top 3 most relevant chunks for each query


    # ------------------------------
    # BUILD THE RAG CHAIN (RETRIEVAL + LLM)
    # ------------------------------

    rag = RetrievalQA.from_chain_type(
        llm=client.chat.completions,
        chain_type="stuff",     # simplest method: stuff retrieved chunks + query into LLM prompt
        retriever=retriever
    )


    # ------------------------------
    # ASK A QUESTION
    # ------------------------------

    st.subheader("Ask a question about your PDF:")
    query = st.text_input("Enter your question:")

    if query:
        result = rag.run(query)    # run RAG pipeline
        st.write("### Answer:")
        st.write(result)           # show answer
