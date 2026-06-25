import streamlit as st
import joblib

# Load model
model = joblib.load("ticket_classifier.pkl")
vectorizer = joblib.load("vectorizer.pkl")

st.set_page_config(page_title="Support Ticket Classification")

st.title("🎫 Support Ticket Classification")

st.write("Enter a customer support ticket to predict its category.")

ticket = st.text_area("Enter Support Ticket")

if st.button("Classify"):

    if ticket.strip():

        ticket_vector = vectorizer.transform([ticket])

        prediction = model.predict(ticket_vector)[0]

        st.success(f"Predicted Category: {prediction}")

        if prediction == "Network":
            st.info("🌐 Route to Network Support Team")

        elif prediction == "Hardware":
            st.info("💻 Route to Hardware Team")

        elif prediction == "Software":
            st.info("🖥️ Route to Software Team")

        elif prediction == "Login":
            st.info("🔑 Route to Authentication Team")

        elif prediction == "Email":
            st.info("📧 Route to Email Support")

        elif prediction == "Performance":
            st.info("⚡ Route to Performance Team")

    else:
        st.warning("Please enter a support ticket.")