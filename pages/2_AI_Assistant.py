import streamlit as st
import assistant

st.title("AI Traffic Assistant")
st.caption("Ask about the vehicles in the processed video. Answers come from the vehicles_df table.")

try:
    assistant.ollama.models.list()                # is Ollama running?
except Exception:
    st.warning("Ollama is not running on this machine. Install it from ollama.com, "
               "run `ollama pull qwen2.5:7b`, then reload this page.")
    st.stop()

if "chat" not in st.session_state:
    st.session_state.chat = assistant.new_chat()
    st.session_state.messages = []

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["text"])

question = st.chat_input("e.g. Who was the fastest car?")
if question:
    st.chat_message("user").write(question)
    st.session_state.messages.append({"role": "user", "text": question})
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer = assistant.ask(st.session_state.chat, question)
        st.write(answer)
    st.session_state.messages.append({"role": "assistant", "text": answer})

if st.button("New chat"):
    st.session_state.pop("chat")
    st.rerun()
