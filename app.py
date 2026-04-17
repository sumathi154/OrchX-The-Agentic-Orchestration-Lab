import streamlit as st
import os
from pathlib import Path
from typing import Annotated, TypedDict
from dotenv import load_dotenv

# File Processing Imports
import PyPDF2
from docx import Document
from io import BytesIO

# LangChain & Groq Imports
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter

# LangGraph Imports
from langgraph.graph import StateGraph, END

# Load API Key
env_path = Path('.') / '.env'
load_dotenv(dotenv_path=env_path)
groq_api_key = os.getenv("GROQ_API_KEY")

# --- 1. FILE PROCESSING UTILITY ---
def extract_text_from_file(uploaded_file):
    extension = uploaded_file.name.split('.')[-1].lower()
    if extension == 'txt':
        return uploaded_file.read().decode("utf-8")
    elif extension == 'pdf':
        pdf_reader = PyPDF2.PdfReader(BytesIO(uploaded_file.read()))
        text = ""
        for page in pdf_reader.pages:
            text += page.extract_text()
        return text
    elif extension in ['doc', 'docx']:
        doc = Document(BytesIO(uploaded_file.read()))
        return "\n".join([para.text for para in doc.paragraphs])
    else:
        return None

# --- 2. LLM & LOGIC ---
llm = ChatGroq(temperature=0.7, model_name="llama-3.3-70b-versatile", groq_api_key=groq_api_key)

def run_langchain_summarizer(file_content):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=200)
    chunks = text_splitter.split_text(file_content)
    prompt = ChatPromptTemplate.from_template("Summarize this document content professionally:\n\n{context}")
    chain = prompt | llm
    return chain.invoke({"context": chunks[0]}).content

class BlogState(TypedDict):
    topic: str
    draft: str
    critique: str
    revision_count: int

def writer_node(state: BlogState):
    prompt = f"Write a blog about {state['topic']}. Address this critique: {state['critique']}"
    return {"draft": llm.invoke(prompt).content, "revision_count": state['revision_count'] + 1}

def critic_node(state: BlogState):
    prompt = f"Critique this blog for clarity. If excellent, say 'APPROVED'. Post: {state['draft']}"
    return {"critique": llm.invoke(prompt).content}

def build_blog_graph():
    workflow = StateGraph(BlogState)
    workflow.add_node("writer", writer_node)
    workflow.add_node("critic", critic_node)
    workflow.set_entry_point("writer")
    workflow.add_edge("writer", "critic")
    workflow.add_conditional_edges("critic", lambda x: "end" if "APPROVED" in x['critique'] or x['revision_count'] >= 2 else "rewrite", {"rewrite": "writer", "end": END})
    return workflow.compile()

# --- 3. STREAMLIT UI ---
st.set_page_config(page_title="OrchX: Chain & Graph Lab", layout="wide")
st.title("🛡️ OrchX: Advanced Orchestration")

# --- REFRESH LOGIC ---
if 'refresh' not in st.session_state:
    st.session_state.refresh = False

def reset_app():
    for key in st.session_state.keys():
        del st.session_state[key]
    st.rerun()

with st.sidebar:
    st.header("Lab Module")
    mode = st.radio("Select Workflow:", ("LangChain (Doc Summarizer)", "LangGraph (Cyclic Blog Agent)"))
    st.divider()
    if st.button("🔄 REFRESH APP", use_container_width=True):
        reset_app()
    st.info("OrchX uses Llama-3.3-70b for sub-second reasoning.")

# --- MODULE 1: LANGCHAIN ---
if mode == "LangChain (Doc Summarizer)":
    st.subheader("📄 Multi-Format Summarizer (Linear Chain)")
    uploaded_file = st.file_uploader("Upload PDF, DOCX, or TXT", type=["pdf", "docx", "doc", "txt"])
    
    if uploaded_file and st.button("Generate Summary"):
        with st.spinner("Extracting and analyzing..."):
            text_content = extract_text_from_file(uploaded_file)
            if text_content:
                summary = run_langchain_summarizer(text_content)
                st.success("Summary Complete")
                st.markdown(summary)
            else:
                st.error("Could not read file content.")

# --- MODULE 2: LANGGRAPH ---
elif mode == "LangGraph (Cyclic Blog Agent)":
    st.subheader("✍️ Agentic Blog Writer (Cyclic Graph)")
    topic = st.text_input("Enter a blog topic:", placeholder="AI in 2026")
    
    if topic and st.button("Start Agent"):
        with st.spinner("Agent is drafting and critiquing..."):
            app = build_blog_graph()
            final_output = app.invoke({"topic": topic, "draft": "", "critique": "", "revision_count": 0})
            st.success(f"Final Version (Revisions: {final_output['revision_count']})")
            st.markdown(final_output['draft'])
            with st.expander("View Agent Critique"):
                st.write(final_output['critique'])