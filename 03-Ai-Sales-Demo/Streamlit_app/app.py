# ------------------------------
# IMPORT LIBRARIES
# ------------------------------

import streamlit as st  # UI framework for demos
from openai import OpenAI  # OpenAI client for LLMs
import os  # to access environment variables

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
# create the OpenAI client using your API key


# ------------------------------
# UI SETUP
# ------------------------------

st.title("🤖 AI Sales Call Analyzer")
st.write("Paste sales call notes to extract insights, objections, pain points, and next steps.")


# ------------------------------
# USER INPUT
# ------------------------------

call_notes = st.text_area(
    "Paste your meeting notes here:",
    height=300
)
# Text area where user drops sales notes


# ------------------------------
# PROCESS NOTES USING LLM
# ------------------------------

if st.button("Analyze"):
    # Button triggers the call to the LLM

    prompt = f"""
    You are a Sales Engineer assisting with call analysis.

    Extract from the following notes:
    - Customer pain points
    - Opportunities
    - Technical objections
    - Business objections
    - Proposed next steps
    - Recommended follow-up email

    Notes:
    {call_notes}
    """

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    output = response.choices[0].message["content"]
    # extract model output text

    st.subheader("📌 Analysis:")
    st.write(output)
