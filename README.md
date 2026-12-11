# ICMR Clinical Q&A – Knowledge Graph-Based RAG System

An AI-powered clinical question-answering system that uses official Indian Council of Medical Research (ICMR) Standard Treatment Workflows (STWs) to answer clinical questions with evidence-grounded responses and source citations.

The system combines **Retrieval-Augmented Generation (RAG), Knowledge Graphs, Hybrid Retrieval, and Large Language Models (LLMs)** to retrieve relevant clinical information from ICMR documents and generate context-aware answers.

---

## 1. Project Overview

Traditional document-based question-answering systems primarily rely on semantic similarity to retrieve relevant text. However, clinical questions may require understanding relationships between medical concepts, conditions, diagnostic criteria, classifications, and monitoring recommendations.

This project addresses that challenge through a hybrid retrieval architecture combining:

- **Vector Search:** Retrieves semantically relevant information from clinical documents.
- **Knowledge Graph:** Represents extracted clinical concepts and their relationships.
- **Hybrid Retrieval:** Combines vector retrieval with graph-based traversal to improve evidence retrieval.
- **LLM-Based Answer Generation:** Generates answers using retrieved clinical evidence.
- **Citation Validation:** Checks whether generated answers reference valid retrieved evidence.
- **Evidence-Based Abstention:** Avoids generating answers when sufficient supporting information is unavailable.

The application provides a React-based user interface and a FastAPI backend.

## 2. Key Features

- Ingests official ICMR Standard Treatment Workflow PDFs.
- Extracts text and page-level information using PyMuPDF.
- Extracts candidate clinical entities and relationships using Groq LLMs.
- Builds a directed knowledge graph using NetworkX.
- Stores document embeddings in ChromaDB.
- Uses Hugging Face Sentence Transformers for semantic embeddings.
- Performs hybrid vector and graph-based retrieval.
- Generates evidence-grounded clinical answers using Groq.
- Provides source citations referencing the original PDF documents.
- Validates citation IDs and source coverage for comparison questions.
- Applies safety checks to prevent unsupported treatment recommendations.
- Abstains when relevant clinical evidence is unavailable.
- Provides a React frontend connected to a FastAPI backend.

## 3. Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Frontend | React.js |
| Backend | FastAPI |
| LLM Provider | Groq |
| LLM Model | llama-3.3-70b-versatile (configurable) |
| LLM Framework / Workflow | Direct Groq API integration |
| PDF Processing | PyMuPDF |
| Knowledge Graph | NetworkX |
| Vector Database | ChromaDB |
| Embedding Model | sentence-transformers/all-MiniLM-L6-v2 |
| Data Validation | Pydantic |
| API Server | Uvicorn |
| Frontend Build Tool | Vite |
| Version Control | Git |

## 4. System Architecture

```text
             Official ICMR STW PDFs
                       |
                       v
                PDF Ingestion
                  (PyMuPDF)
                       |
                       v
               Text Extraction
                       |
                       v
             Clinical Knowledge
                  Extraction
                 (Groq LLM)
                       |
             +---------+---------+
             |                   |
             v                   v
       Knowledge Graph       Vector Database
          (NetworkX)            (ChromaDB)
             |                   |
             +---------+---------+
                       |
                       v
                Hybrid Retrieval
             Vector + Graph Search
                       |
                       v
               Retrieved Evidence
                       |
                       v
              LLM Answer Generation
                    (Groq)
                       |
                       v
              Citation Validation
              + Safety Validation
                       |
             +---------+---------+
             |                   |
             v                   v
       Supported Answer       Abstention
             |                   |
             +---------+---------+
                       |
                       v
                  FastAPI
                       |
                       v
                 React UI
```

## 5. Project Structure

```text
icmr-clinical-rag/
│
├── backend/
│   └── main.py
│
├── frontend/
│   ├── src/
│   ├── public/
│   ├── package.json
│   ├── package-lock.json
│   └── vite.config.js
│
├── src/
│   ├── ingest.py
│   ├── extract_knowledge.py
│   ├── graph_builder.py
│   ├── inspect_graph.py
│   ├── vector_store.py
│   ├── retrieval.py
│   └── qa.py
│
├── data/
│   ├── raw/
│   │   ├── 1726567245_diabetes_mellitus_type_2.pdf
│   │   └── 1778941063_hypertensioninadults_final.pdf
│   │
│   └── processed/
│       ├── pages.json
│       ├── candidate_knowledge.json
│       ├── clinical_graph.graphml
│       └── other generated files
│
├── .env
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```


## 6. Data Sources

The system currently uses the following official ICMR Standard Treatment Workflows:

| Document | Subject |
|---|---|
| `1726567245_diabetes_mellitus_type_2.pdf` | Diabetes Mellitus Type 2 |
| `1778941063_hypertensioninadults_final.pdf` | Hypertension in Adults |

The documents are stored locally in `data/raw/`.

Only information available in the ingested documents is used as the evidence base for answering questions.

## 7. Installation and Setup

### Prerequisites

Install the following before running the project:

- Python 3.10 or later (use a version compatible with your installed dependencies).
- Node.js and npm.
- Git.
- A Groq API key.

### Step 1: Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd icmr-clinical-rag
```

If you are running the project from an existing local folder, skip this step.

### Step 2: Create a Python Virtual Environment

**Windows PowerShell:**

```powershell
python -m venv venv
```

Activate it:

```powershell
.\venv\Scripts\Activate.ps1
```

If activation is blocked by the execution policy, use:

```powershell
.\venv\Scripts\activate.bat
```

### Step 3: Install Python Dependencies

```powershell
pip install -r requirements.txt
```

### Step 4: Configure Environment Variables

Create a `.env` file in the project root.

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=llama-3.3-70b-versatile
```

Replace the placeholder with your own Groq API key.


## 8. Build the Knowledge Base

Run the following commands from the project root in the specified order.

### Step 1: Extract Text from ICMR PDFs

```powershell
python -m src.ingest
```

This module:

- Reads PDFs from `data/raw/`.
- Extracts page-level text using PyMuPDF.
- Stores extracted information in `data/processed/pages.json`.
- Generates supporting processed data used by later stages.

### Step 2: Extract Clinical Knowledge

```powershell
python -m src.extract_knowledge
```

This module:

- Processes extracted document text.
- Uses the Groq LLM to identify candidate clinical entities.
- Extracts candidate relationships between entities.
- Validates the extracted structured information.
- Saves candidate knowledge for graph construction.

### Step 3: Build the Knowledge Graph

```powershell
python -m src.graph_builder
```

This module:

- Loads extracted clinical entities and relationships.
- Checks relationships against available source evidence.
- Builds a directed graph using NetworkX.
- Saves the generated graph as a GraphML file.
- Maintains relationships requiring further review separately where applicable.

### Step 4: Inspect the Knowledge Graph

```powershell
python -m src.inspect_graph
```

This module helps inspect graph statistics, nodes, edges, and relationship information.

### Step 5: Build the Vector Database

```powershell
python -m src.vector_store
```

This module:

- Splits clinical document text into overlapping chunks.
- Generates embeddings using `all-MiniLM-L6-v2`.
- Stores document chunks and metadata in ChromaDB.
- Prepares the vector index for semantic retrieval.

**Important:** Run the ingestion and indexing pipeline again whenever the source documents or extraction configuration changes. Avoid rebuilding an existing persistent collection unnecessarily unless you intend to recreate the index.

## 9. Run the Backend

Open a terminal in the project root.

Activate the virtual environment:

```powershell
.\venv\Scripts\Activate.ps1
```

Start the FastAPI server:

```powershell
uvicorn backend.main:app --reload
```

The backend should be available at:

```text
http://127.0.0.1:8000
```

### Backend API Endpoints

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | Check backend health |
| `/api/ask` | POST | Submit a clinical question |

FastAPI interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

Check the health endpoint:

```text
http://127.0.0.1:8000/health
```

## 10. Run the React Frontend

Open a second terminal.

Navigate to the frontend folder:

```powershell
cd frontend
```

Install frontend dependencies:

```powershell
npm install
```

Start the React development server:

```powershell
npm run dev
```

Vite will display a local URL, typically:

```text
http://localhost:5173
```

Open that URL in your browser.

Ensure that the FastAPI backend is running while using the frontend.

## 11. Example Questions to Ask

The following questions are based on the two ICMR documents currently included in the knowledge base.

### A. Diabetes Mellitus Type 2

**Diagnostic criteria**

- What are the diagnostic criteria for Type 2 diabetes?
- What is the fasting plasma glucose threshold for diabetes?
- What is the 2-hour OGTT glucose threshold?
- What HbA1c value is used as a diagnostic threshold?
- Under what conditions is random plasma glucose used for diagnosis?

**Understanding diabetes**

- What clinical information about Type 2 diabetes is available in the ICMR workflow?
- What diagnostic parameters are mentioned in the diabetes document?

### B. Hypertension in Adults

**Classification**

- How is hypertension classified in adults?
- What is the difference between Grade 1 and Grade 2 hypertension?
- What systolic and diastolic BP values correspond to Grade 3 hypertension?
- What are the normal and elevated blood pressure ranges?

**Diagnosis**

- What is the diagnostic threshold for hypertension in adults?
- How many separate clinic visits are specified for hypertension diagnosis?

**Monitoring**

- What should be monitored in adults aged 65 years and above with hypertension?
- When should orthostatic blood pressure be assessed in older hypertensive adults?

**Blood pressure management**

- What blood pressure target is mentioned for adults with diabetes and hypertension?
- What risk factors for hypertension are identified in the document?

### C. Cross-Document and Comparison Questions

These questions test the hybrid retrieval system's ability to retrieve evidence from multiple documents.

- Compare the diagnostic criteria for diabetes and hypertension.
- Compare the clinical parameters used in diabetes and hypertension diagnosis.
- What is the difference between diabetes diagnostic thresholds and hypertension classification thresholds?
- Which document provides information about blood pressure monitoring in older adults?
- What information is available about hypertension in patients with diabetes?

### D. Unsupported Questions

These questions test whether the application correctly abstains when sufficient supporting evidence is unavailable.

- What is the treatment for malaria?
- What are the latest international guidelines for heart failure?
- What is the recommended treatment dosage for an unrelated medical condition?

The system should not invent answers when the necessary supporting evidence is absent.

**Note:** These are example test questions, not clinical recommendations. The answer depends on the actual content retrieved from the available documents.

## 12. Retrieval and Answer Generation Workflow

When a user submits a question, the application follows this process:

1. Receives the question through the React frontend.
2. Sends the request to the FastAPI backend.
3. Retrieves semantically relevant document chunks from ChromaDB.
4. Identifies relevant clinical entities in the knowledge graph.
5. Performs graph traversal to retrieve related evidence.
6. Combines relevant vector and graph results.
7. Passes retrieved evidence to the Groq LLM.
8. Generates an answer constrained by the retrieved source information.
9. Validates generated citation IDs against retrieved evidence.
10. Applies answer safety and evidence checks.
11. Returns the answer and supporting source information to the frontend.

If the system cannot retrieve sufficient evidence, it returns an abstention response instead of generating an unsupported clinical answer.

## 13. Safety and Validation

Since the application works with clinical information, evidence grounding and answer validation are important.

The project includes:

- Citation ID validation to reject citations that do not exist in the retrieved evidence.
- Comparison coverage validation to ensure both relevant source documents are cited for cross-document comparisons.
- Checks against unsupported treatment-related claims in classification questions.
- Conservative handling of grade-specific treatment questions where graph relationships have not been clinically reviewed.
- Abstention when retrieved evidence is insufficient.


## 14. Limitations

- The current knowledge base contains only the included ICMR documents.
- Answers are limited by the quality and completeness of the source documents.
- PDF text extraction can be challenging for complex clinical flowcharts.
- LLM-based knowledge extraction may produce candidate relationships that require clinical review.
- Citation validation checks citation references but cannot guarantee that every generated statement is fully supported by its cited passage.
- The system does not replace clinical judgment or professional medical advice.
- The application is an educational and technical prototype, not a clinically validated diagnostic or treatment system.

## 15. Troubleshooting

### Groq API Key Error

Check that `.env` exists in the project root and contains a valid API key.

Restart the backend after modifying environment variables.

### ChromaDB Collection or Retrieval Issues

Check the persistent database path and collection configuration in `src/vector_store.py`.

If the embedding model, distance metric, or document collection configuration changes, recreate the index and rebuild it from the source documents.

### Module Not Found

Activate the virtual environment and install dependencies:

```powershell
pip install -r requirements.txt
```

### Frontend Cannot Connect to Backend

- Confirm that FastAPI is running.
- Check the backend URL configured in the React application.
- Verify CORS configuration in `backend/main.py`.
- Inspect browser developer tools for network errors.

### No Supporting Evidence Found

Check that:

- The source PDFs are present in `data/raw/`.
- The ingestion pipeline completed successfully.
- The graph and vector database were generated.
- The question is related to the available ICMR documents.
- Retrieval thresholds and collection configuration are correct.

## 16. Future Enhancements

- Add more official ICMR Standard Treatment Workflows.
- Improve clinical entity and relationship extraction.
- Introduce expert-reviewed knowledge graph relationships.
- Add graph visualization and evidence exploration.
- Improve retrieval evaluation using Recall@K and other metrics.
- Add automated answer evaluation and faithfulness checks.
- Support more complex multi-document clinical questions.
- Introduce document-level and page-level evidence navigation.
