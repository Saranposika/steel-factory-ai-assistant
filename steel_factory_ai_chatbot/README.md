# Steel Factory AI Chatbot (Local / No API Key)

This project creates a local browser-based chatbot for the uploaded steel factory
Excel workbook. It uses:
- PyCharm as the code editor / Python environment
- Streamlit for the browser interface
- Pandas and OpenPyXL to read Excel worksheets
- Sentence Transformers for semantic retrieval
- Ollama for local LLM answers

No SQL database or paid LLM API key is required.

## 1. Install the software

1. Install PyCharm: https://www.jetbrains.com/pycharm/download/
2. Install Python 3.11 or 3.12: https://www.python.org/downloads/macos/
3. Install Ollama: https://ollama.com/download

## 2. Download a local AI model

Open the macOS Terminal app and run:

```bash
ollama pull llama3.2:3b
```

Test it:

```bash
ollama run llama3.2:3b
```

Type a question, then type `/bye` to exit. Keep Ollama running when using the app.

## 3. Open this project in PyCharm

1. Extract the ZIP file.
2. Open PyCharm.
3. Choose Open and select the extracted `steel_factory_ai_chatbot` folder.
4. Open the PyCharm Terminal panel.
5. Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

6. Install dependencies:

```bash
pip install -r requirements.txt
```

## 4. Start the chatbot

Put your `.xlsx` workbook somewhere easy to find. In the PyCharm Terminal, run:

```bash
streamlit run app.py
```

A local browser tab should open. If it does not, copy the local URL shown in Terminal
(usually http://localhost:8501) into your browser.

Upload the Excel workbook using the upload control.

## 5. Important notes

- First startup downloads the `all-MiniLM-L6-v2` embedding model. Internet is needed
  for this initial download; subsequent use can be local if the model is cached.
- Ollama model download also requires internet once.
- The workbook is read by the app; it is not uploaded to a cloud AI service by this code.
- The app uses semantic retrieval. It is suitable for questions about relevant rows,
  but it is not yet a fully validated accounting/production analytics system.
- Do not rely on semantic retrieval alone for complete totals, rankings, or date-range
  calculations across every row. Add dedicated Pandas calculation functions and validate
  the workbook's column meanings before using it for business-critical figures.
- The header row mapping is based on the supplied March 2026 workbook. If the workbook
  layout changes, update HEADER_ROWS and SECOND_HEADER_ROWS in app.py.
- Before exposing this to external customers, remove confidential supplier, invoice,
  pricing, employee, or internal production details that customers should not see.
- This version does not implement user logins, role permissions, or public hosting.
