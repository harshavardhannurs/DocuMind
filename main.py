from documind.retrieval import query_llm
import streamlit as st

st.set_page_config(page_title="DocuMind", layout="centered")
st.title("DocuMind")
st.subheader("AI-Powered Documentation Assistant")

with st.sidebar:
    st.subheader("Session Settings")
    if st.button("Clear Chat History", width="stretch"):
        st.session_state.pop("messages", [])
        st.rerun()

st.session_state.setdefault("messages", [
    {
        "role": "assistant",
        "content": "Hello! How can I assist you today?",
        "sources": []
    }
])

for message in st.session_state.messages:
    with st.chat_message(name=message["role"], width="stretch"):
        st.markdown(message["content"])

        if message["role"] == "assistant" and message.get("sources"):
            with st.expander("Sources", expanded=False):
                for source in message["sources"]:
                    st.markdown(source)

prompt = st.chat_input("Ask me anything about PyTorch")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response, sources = query_llm(str(prompt))
        st.session_state.messages.append({"role": "assistant", "content": response, "sources": sources})
        st.markdown(response)
        with st.expander(label="Sources", expanded=False):
            for source in sources:
                st.markdown(source)

    st.rerun()


