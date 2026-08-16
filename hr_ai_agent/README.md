# HR AI Agent — AI & ML Department

A polished, document-grounded HR policy assistant based on the RAG approach in the supplied ZIP project.

## What it does

- Upload multiple HR policy PDFs and DOCX files.
- Extract and chunk policy content.
- Store embeddings in persistent ChromaDB.
- Retrieve the most relevant policy sections for each employee question.
- Generate answers with Cohere using only retrieved policy context.
- Show source document, page and chunk information.
- Avoid inventing policy when the answer is not in the knowledge base.
- Keep the chat history and indexed-document list in the Streamlit session.

## Architecture

`Employee → Streamlit UI → Retriever (Chroma) → Policy context → Cohere LLM → Answer + sources`

The important RAG steps are:

1. **Ingestion**: PDF/DOCX → text → chunks.
2. **Embedding**: chunks → Cohere embeddings.
3. **Retrieval**: employee question → top-k similar chunks.
4. **Generation**: question + retrieved context → Cohere.
5. **Grounding**: system prompt explicitly prevents unsupported HR policy claims.

## Run locally

Python 3.10+ is recommended.

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

Copy `.env.example` to `.env`, then add your own Cohere API key.

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit.

## Suggested HR policy documents

- Employee handbook
- Leave and attendance policy
- Work-from-home policy
- Recruitment and probation policy
- Performance appraisal policy
- Promotion policy
- Salary/benefits policy
- Code of conduct
- Grievance and disciplinary procedure
- POSH / workplace conduct policy
- Training and professional development policy

## Important security note

Do **not** put an API key directly in source code. The original sample project contains a hard-coded Cohere key; this version intentionally removes that pattern and reads `COHERE_API_KEY` from `.env` / the deployment environment.

For production, also add authentication, role-based access, encrypted storage, audit logging, document access controls and a process for HR to approve policy updates.

## Good demo questions

- How many casual leave days can an employee take?
- What is the procedure for applying leave?
- Who approves leave requests?
- What is the attendance requirement?
- What is the probation period?
- What is the appraisal process?
- What is the grievance procedure?
- What documents are required for reimbursement?

The answer should always be based on the uploaded policies. If the policy is missing, the agent should say so rather than guessing.
