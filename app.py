
import streamlit as st
import json
import nltk
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Download required NLTK data
nltk.download('punkt', quiet=True)

# Load FAQ dataset
with open("faqs.json", "r") as file:
    faqs = json.load(file)

# Extract questions and answers
questions = [faq["question"] for faq in faqs]
answers = [faq["answer"] for faq in faqs]

# Text preprocessing
def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    return text

# Prepare FAQ questions
processed_questions = [preprocess(q) for q in questions]

# Convert questions into TF-IDF vectors
vectorizer = TfidfVectorizer()
faq_vectors = vectorizer.fit_transform(processed_questions)

# Chatbot response function
def get_response(user_question):

    cleaned_question = preprocess(user_question)

    user_vector = vectorizer.transform([cleaned_question])

    similarity = cosine_similarity(user_vector, faq_vectors)

    best_match = similarity.argmax()
    score = similarity[0][best_match]

    if score < 0.2:
        return "Sorry, I couldn't understand your question. Please ask something related to college FAQs."

    return answers[best_match]


# Streamlit interface
st.title("🎓 Smart College FAQ Chatbot")

st.write("Ask me anything about college!")

user_question = st.text_input("Enter your question:")

if st.button("Ask"):
    if user_question.strip():
        response = get_response(user_question)
        st.success(response)
    else:
        st.warning("Please enter a question.")
