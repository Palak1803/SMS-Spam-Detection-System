
import streamlit as st
import joblib

st.set_page_config(
    page_title="SMS Spam Detector",
    page_icon="📩",
    layout="centered"
)

# Load trained ML files
model = joblib.load("spam_model.pkl")
tfidf = joblib.load("tfidf_vectorizer.pkl")

# Custom CSS
st.markdown("""
<style>

/* Make typed text visible in input fields */
.stTextArea textarea,
.stTextInput input {
    background-color: #ffffff !important;
    color: #222222 !important;
    -webkit-text-fill-color: #222222 !important;
}

/* Placeholder text */
.stTextArea textarea::placeholder,
.stTextInput input::placeholder {
    color: #777777 !important;
    -webkit-text-fill-color: #777777 !important;
}

/* Input labels */
.stTextArea label,
.stTextInput label {
    color: #ffffff !important;
}

.stApp {
    background: linear-gradient(135deg, #101329, #20204a);
    color: white;
}
.main-title {
    text-align: center;
    font-size: 38px;
    font-weight: bold;
    color: #b9a7ff;
}
.subtitle {
    text-align: center;
    color: #c7c7dc;
    font-size: 16px;
}
.result-card {
    padding: 20px;
    border-radius: 15px;
    text-align: center;
    background: #292b50;
}
</style>
""", unsafe_allow_html=True)


# Header
st.markdown(
    '<div class="main-title">📩 SMS SPAM DETECTOR</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">An Intelligent Machine Learning Application</div>',
    unsafe_allow_html=True
)

st.write("")
st.divider()

st.subheader("🔍 Analyze Your Message")
st.write("Enter an SMS message below to check whether it is spam or safe.")

message = st.text_area(
    "Your SMS Message",
    placeholder="Example: Congratulations! You have won a prize...",
    height=150
)

col1, col2 = st.columns(2)

with col1:
    check = st.button("🔎 Check Message", use_container_width=True)

with col2:
    clear = st.button("🧹 Clear", use_container_width=True)

if clear:
    st.rerun()

if check:
    if not message.strip():
        st.warning("Please enter a message first.")
    else:
        transformed_message = tfidf.transform([message])
        prediction = model.predict(transformed_message)[0]
        probabilities = model.predict_proba(transformed_message)[0]
        confidence = max(probabilities) * 100

        st.divider()
        st.subheader("📊 Analysis Result")

        if prediction == 1:
            st.error("🚨 SPAM MESSAGE DETECTED!")
            st.write("This message may contain unwanted or suspicious content.")
        else:
            st.success("✅ NOT SPAM")
            st.write("The model classified this message as normal.")

        st.metric("Prediction Probability", f"{confidence:.2f}%")

        st.caption(
            "Model probability is an estimate, not a guarantee "
            "that the classification is correct."
        )


st.divider()

# Project information
st.subheader("🤖 About This Project")
st.write("""
This project uses Machine Learning to classify SMS messages
as Spam or Not Spam.

**Technologies Used:**
- Python
- Scikit-learn
- TF-IDF Vectorization
- Multinomial Naive Bayes
- Streamlit
""")

st.markdown(
    "<center>Developed as an AI/ML Mini Project</center>",
    unsafe_allow_html=True
)

