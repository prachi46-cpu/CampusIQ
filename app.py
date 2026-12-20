
    import streamlit as st
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="CampusIQ", page_icon="🎓")

st.title("🎓 CampusIQ")
st.subheader("AI-Powered RAG Study Assistant")

uploaded_file = st.file_uploader("Upload your PDF", type=["pdf"])

if uploaded_file:
    reader = PdfReader(uploaded_file)
    text = ""

    for page in reader.pages:
        text += (page.extract_text() or "") + "\n"

    words = text.split()

    chunks = [
        " ".join(words[i:i + 150])
        for i in range(0, len(words), 120)
    ]

    if not chunks:
        st.error("No readable text found.")
    else:
        st.success("PDF processed successfully!")
        st.write("Total chunks:", len(chunks))

        question = st.text_input("Ask a question:")

        if question:
            vectorizer = TfidfVectorizer(
                stop_words="english"
            )

            vectors = vectorizer.fit_transform(
                chunks + [question]
            )

            scores = cosine_similarity(
                vectors[-1], vectors[:-1]
            ).flatten()

            best_index = scores.argmax()

            if scores[best_index] == 0:
                st.warning("No relevant information found.")
            else:
                st.subheader("Retrieved Information")
                st.write(chunks[best_index])
                st.write("Similarity:", round(scores[best_index], 2))
else:
    st.info("Upload your college PDF to begin.")