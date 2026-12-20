
    import streamlit as st
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="CampusIQ",
    page_icon="🎓",
    layout="centered"
)

st.title("🎓 CampusIQ")
st.subheader("AI-Powered RAG Study Assistant")

st.write(
    "Upload your college notes and ask questions "
    "to find relevant answers."
)

uploaded_file = st.file_uploader(
    "Upload your study PDF",
    type=["pdf"]
)

if uploaded_file:
    reader = PdfReader(uploaded_file)
    text = ""

    for page in reader.pages:
        text += (page.extract_text() or "") + "\n"

    words = text.split()

    chunks = [
        " ".join(words[i:i + 150])
        for i in range(0, len(words), 120)
        if words[i:i + 150]
    ]

    if not chunks:
        st.error("No readable text found in this PDF.")
        st.stop()

    st.success("PDF processed successfully!")

    st.info(f"Total text chunks: {len(chunks)}")

    question = st.text_input(
        "Ask a question from your PDF:"
    )

    if question:
        vectorizer = TfidfVectorizer(
            stop_words="english"
        )

        vectors = vectorizer.fit_transform(
            chunks + [question]
        )

        scores = cosine_similarity(
            vectors[-1],
            vectors[:-1]
        ).flatten()

        best_indices = scores.argsort()[::-1][:3]

        if scores[best_indices[0]] == 0:
            st.warning(
                "I couldn't find relevant information "
                "in your PDF."
            )
        else:
            st.subheader("📚 Retrieved Answer")

            for index in best_indices:
                if scores[index] > 0:
                    st.write(chunks[index])
                    st.caption(
                        f"Similarity score: {scores[index]:.2f}"
                    )
                    st.divider()

            st.caption(
                "CampusIQ retrieves relevant PDF content. "
                "AI-generated answers will be added in the next upgrade."
            )

else:
    st.info("Upload a PDF to start studying!")