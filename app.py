import streamlit as st 
import os 
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate


## loading env variables 
load_dotenv()
os.environ["HF_TOKEN"] = os.getenv("HF_TOKEN")
groq_api_key = os.getenv("GROQ_API_KEY")

# LLM model 
llm = ChatGroq(api_key=groq_api_key, model="llama-3.1-8b-instant")

# Prompt
prompt = ChatPromptTemplate.from_template(
     """
    Answer the questions based on the provided context only.
    Please provide the most accurate respone based on the question
    <context>
    {context}
    <context>
    Question:{input}

    """
)

def create_vector_embedding():
    if "vectors" not in st.session_state:
        st.session_state.embedding = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        st.session_state.loader = PyPDFDirectoryLoader("research_papers")
        st.session_state.docs = st.session_state.loader.load()
        st.session_state.text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=200)
        st.session_state.splitted_docs = st.session_state.text_splitter.split_documents(st.session_state.docs)
        st.session_state.vectordb = FAISS.from_documents(st.session_state.splitted_docs, st.session_state.embedding)

st.title("RAG Documents Q&A Chatbot")
user_input = st.text_input("Ask Your Questions!")

if st.button("Create Embedding"):
    create_vector_embedding()
    st.write("Documents succesfully loaded!")

if user_input :
    document_chain = create_stuff_documents_chain(llm,prompt) # Add the context to the prompt 
    retriever = st.session_state.vectordb.as_retriever()
    retriever_chain = create_retrieval_chain(retriever,document_chain)
    response = retriever_chain.invoke({'input':user_input})
    st.write(response['answer'])

    with st.expander("Document similarity Search"):
        for i,doc in enumerate(response['context']):
            st.write(doc.page_content)
            st.write('------------------------')
