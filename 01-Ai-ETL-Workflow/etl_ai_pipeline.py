import pandas as pd   # pandas is used for data manipulation and handling CSV files
from openai import OpenAI  # import OpenAI client to interact with OpenAI's API
import os   # os lets us access environment variables like our API key

# Create the OpenAI client using your API key stored in an environment variable
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Load the CSV file into a pandas DataFrame
df = pd.read_csv("complaints.csv")   # reads a CSV file containing customer complaints

# Clean the description column to remove newlines and extra spaces
df["description_clean"] = (
    df["description"]          # take the original column
    .astype(str)               # ensure text is string format
    .str.replace("\n", " ")    # replace newlines with spaces
    .str.strip()               # trim leading/trailing spaces
)

# Define a function that sends each complaint text to the LLM to summarise
def summarize_issue(text):
    response = client.chat.completions.create(   # call OpenAI's chat completion endpoint
        model="gpt-4o-mini",                    # lightweight, cheap model for summaries
        messages=[
            {
                "role": "user",
                "content": f"Summarise this customer issue in one sentence: {text}"
            }
        ],
    )
    return response.choices[0].message["content"]   # extract the model's output text

# Apply the summarisation function to each row of the cleaned text column
df["ai_summary"] = df["description_clean"].apply(summarize_issue)

# Save the modified DataFrame (original + clean text + AI summary) into a new CSV
df.to_csv("enriched_complaints.csv", index=False)
