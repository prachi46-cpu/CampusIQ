import streamlit as st
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="CampusIQ", page_icon="🎓")

st.title("🎓 CampusIQ")
st.subheader("AI-Powered RAG Study Assistant")
st.write("Upload your college notes or syllabus PDF and ask questions.")

uploaded_file = st.file_uploader("Upload your PDF", type=["pdf"])

if uploaded_file:
    reader = PdfReader(uploaded_file)
    text = ""

    for page in reader.pages:
        text += page.extract_text() or ""

    words = text.split()
    chunks = [
        " ".join(words[i:i+150])
        for i in range(0, len(words), 120)
        if words[i:i+150]
    ]

    st.success("PDF uploaded and text extracted successfully!")

    question = st.text_input("Ask a question about your PDF")

    if question and chunks:
        vectorizer = TfidfVectorizer()
        vectors = vectorizer.fit_transform(chunks + [question])

        scores = cosine_similarity(
            vectors[-1], vectors[:-1]
        ).flatten()

        best_index = scores.argmax()

        st.subheader("📚 Retrieved Information")
        st.write(chunks[best_index])

        st.caption(
            "This is the retrieval stage of the RAG pipeline."
        )
else:
    st.info("Please upload a PDF to begin.")