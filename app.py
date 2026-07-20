"""Simple Streamlit chat application using LangChain with Azure OpenAI."""

import os

import streamlit as st
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

load_dotenv()

ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT", "https://api.chatgpt.tomtom-global.com")
API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21")
MODEL = os.getenv("AZURE_OPENAI_DEPLOYMENT", "dep-gpt-5.2")
SYSTEM_PROMPT = "You are a helpful assistant."

st.set_page_config(page_title="TomTom AI ChatBot", page_icon="🗺️")
st.title("🗺️ TomTom AI ChatBot")


@st.cache_resource
def get_llm() -> BaseChatModel:
    api_key = os.getenv("AZURE_OPENAI_API_KEY")
    if not api_key:
        st.error("AZURE_OPENAI_API_KEY is not set. Copy .env.example to .env and add your key.")
        st.stop()
    return init_chat_model(
        MODEL,
        model_provider="azure_openai",
        azure_endpoint=ENDPOINT,
        azure_deployment=MODEL,
        api_version=API_VERSION,
        api_key=api_key,
    )


if "messages" not in st.session_state:
    st.session_state.messages = [SystemMessage(content=SYSTEM_PROMPT)]

with st.sidebar:
    st.markdown(f"**Model:** `{MODEL}`")
    if st.button("Clear chat"):
        st.session_state.messages = [SystemMessage(content=SYSTEM_PROMPT)]
        st.rerun()

# Render the conversation so far (skip the system message)
for message in st.session_state.messages:
    if isinstance(message, HumanMessage):
        st.chat_message("user").markdown(message.content)
    elif isinstance(message, AIMessage):
        st.chat_message("assistant").markdown(message.content)

if prompt := st.chat_input("Ask me anything..."):
    st.session_state.messages.append(HumanMessage(content=prompt))
    st.chat_message("user").markdown(prompt)

    llm = get_llm()
    with st.chat_message("assistant"):
        try:
            stream = llm.stream(st.session_state.messages)
            response = st.write_stream(chunk.content for chunk in stream)
        except Exception as exc:
            st.error(f"Request failed: {exc}")
        else:
            st.session_state.messages.append(AIMessage(content=response))
