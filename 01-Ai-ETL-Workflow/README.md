AI-Enhanced ETL Workflow

Overview
This project demonstrates how to take a traditional ETL pipeline and enhance it using GenAI.

The pipeline:
1. Loads customer complaints from a CSV  
2. Cleans the text  
3. Calls an LLM to generate a summary of each complaint  
4. Outputs an enriched CSV with AI-generated insights  

This mimics a real customer use case where support teams need faster issue triage.


Features
- Automated text summarisation  
- Basic text cleaning  
- API integration with OpenAI  
- Business insight generation  
- Fully reproducible ETL pipeline  


Tech Stack
- Python  
- Pandas  
- OpenAI API  
- CSV processing  
- ETL fundamentals  


Files
- `etl_ai_pipeline.py` — Full pipeline code  
- `enriched_complaints.csv` — Output file (generated after running)  


How to Run

1. Install dependencies:
   ```bash
   pip install pandas openai
