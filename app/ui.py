import streamlit as st
import requests

st.title("🧠 Company Policy Assistant")

question = st.text_input("Ask a question")

if st.button("Ask"):
    if question:

        res = requests.post(
            "http://127.0.0.1:8000/query",
            params={"q": question}
        )

        data = res.json()

        st.subheader("Answer")
        st.write(data["answer"])

        st.subheader("Sources")
        st.write(data["sources"])