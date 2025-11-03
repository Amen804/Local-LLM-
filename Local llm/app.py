import streamlit as st
from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from vector import retriever 

model = OllamaLLM(model="llama3.2")


template = """
You are an expert in answering questions and giving suggestions about AI and coding.

Here are some relevant information:
{reviews}

Here is the Question to answer and suggest:
{question}
"""

prompt = ChatPromptTemplate.from_template(template)
chain = prompt | model


st.set_page_config(page_title="AI Chatbot", page_icon="🤖", layout="centered")

st.title("🤖 Yapper AI (Local Chatbot)")
st.caption("Powered by Aman's Motivation")

if "history" not in st.session_state:
    st.session_state.history = []

with st.form("chat_form", clear_on_submit=True):
    question = st.text_input("BRO!!! Kuch Poochooo :", key="user_question_input")
    submitted = st.form_submit_button("Ask")

if submitted:
    if question.strip():
        with st.spinner("Soch kr batata..."):
            try:
            
                reviews = retriever.invoke(question)
                result = chain.invoke({"reviews": reviews, "question": question})

            
                st.session_state.history.append({
                    "question": question,
                    "answer": result
                })
                st.session_state.question = ""
            except Exception as e:
                st.error(f"Error: {e}")
    else:
      st.warning("Please type a question.")


if st.session_state.history:
    st.markdown("---")
    for chat in reversed(st.session_state.history):
        st.markdown(f"**🧑‍💻 You:** {chat['question']}")
        st.markdown(f"**🤖 Yapper:** {chat['answer']}")
        st.markdown("---")
