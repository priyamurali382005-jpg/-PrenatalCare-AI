PrenatalCare-AI

AI-Assisted Prenatal Ultrasound Research Platform

PrenatalCare-AI is an educational and research prototype that combines fetal ultrasound dataset exploration with a document-grounded Retrieval-Augmented Generation (RAG) assistant for antenatal-care information.

The platform integrates data preprocessing, exploratory data analysis, ultrasound image exploration, SQLite database management, a FastAPI backend, a Streamlit dashboard, and document-based information retrieval using a locally hosted language model.

Important Notice

This project is intended for educational and research purposes only. It is not a clinically validated medical system and must not be used for pregnancy diagnosis, monitoring, or treatment decisions.

1. Project Modules

 1.1 Fetal Ultrasound Data Analysis Platform

- Fetal ultrasound metadata preprocessing and validation
- Ultrasound image exploration and analysis
- Patient and image record management
- Analysis of ultrasound planes and dataset distributions
- SQLite database integration
- FastAPI backend and Streamlit dashboard

 1.2 Prenatal Care RAG Assistant

- PDF text extraction and cleaning
- Text chunking and semantic embeddings
- FAISS-based similarity search
- Local language model integration using Ollama
- Source-based citations in generated responses

 2. Technology Stack

| Component | Technologies |
|---|---|
| Programming Language | Python |
| Data Analysis | Pandas, NumPy, Matplotlib, Seaborn |
| Image Processing | OpenCV |
| Database | SQLite |
| Backend | FastAPI, Uvicorn |
| Frontend | Streamlit, Plotly |
| Information Retrieval | Sentence Transformers, FAISS |
| Language Model | Qwen 2.5 3B through Ollama |

3. Dataset

The ultrasound component uses the publicly available dataset:

Maternal fetal ultrasound planes from low-resource imaging settings in five African countries

- Dataset: https://zenodo.org/records/7540448
- DOI: https://doi.org/10.5281/zenodo.7540448
- Countries: Algeria, Egypt, Ghana, Malawi, and Uganda
- Image categories: Abdomen, Brain, Femur, and Thorax
- Processed metadata: 450 records

Dataset Citation

Sendra-Balcells, C. et al. (2023). *Maternal fetal ultrasound planes from low-resource imaging settings in five African countries* (Version 1.0) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.7540448

Download the dataset separately and extract it into:

`data/raw/Zenodo_dataset/`

The original ultrasound dataset is not included in this repository. Follow the dataset record's license, citation, and usage requirements.

4. Prerequisites

Before installation, ensure that you have:

- Python installed and available through the command line
- Git
- The ultrasound dataset downloaded separately
- Ollama installed for the RAG assistant
- Reference PDF documents obtained from their official sources and permitted for processing

5. Installation

Step 1: Clone the Repository

```bash
git clone https://github.com/priyamurali382005-jpg/-PrenatalCare-AI.git PrenatalCare-AI
cd PrenatalCare-AI
```

Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

Step 3: Activate the Environment on Windows

```bash
.venv\Scripts\activate
```

### Step 4: Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

6. Data Preprocessing

Download and extract the ultrasound dataset into:

`data/raw/Zenodo_dataset/`

Run the preprocessing script from the project root:

```bash
python src\data_preprocessing.py
```

This script validates the metadata and image paths and generates the processed metadata required by the application.

7. Database Setup

Create the SQLite database:

```bash
python src\database.py
```

The database is generated locally and is not included in the repository.

8. Running the Application

8.1 FastAPI Backend

Start the backend:

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

API health endpoint:

http://127.0.0.1:8000/health

8.2 Streamlit Dashboard

Open a second terminal, activate the virtual environment, and run:

```bash
.venv\Scripts\activate
streamlit run frontend\streamlit_app.py
```

Keep the FastAPI backend running while using the dashboard.

9. RAG Assistant Setup

Obtain the reference PDF documents from their official sources and place permitted copies in:

`documents/raw/`

Run the following scripts from the project root, in order:

```bash
python src\rag\extract_pdfs.py
python src\rag\clean_text.py
python src\rag\chunk_text.py
python src\rag\create_embeddings.py
python src\rag\create_faiss_index.py
```

These scripts generate the extracted text, cleaned text, chunks, embeddings, and FAISS index locally.

The source PDFs and generated document contents are not included in this repository. Do not redistribute copyrighted documents or extracted contents unless their terms permit it.

10. Local Language Model Setup

Install Ollama:

https://ollama.com/

Download the language model:

```bash
ollama pull qwen2.5:3b
```

Ensure that the Ollama service is running before using the RAG assistant.

11. Evaluation

The project includes scripts for evaluating document retrieval and RAG responses.

Run:

```bash
python src\rag\evaluate_rag_answers.py
```

Automated checks include:

- Citation formatting
- Source and page validation

These checks do not establish factual completeness, clinical correctness, or medical safety. They are technical evaluation checks only.

12. Project Structure

```text
PrenatalCare-AI/
│
├── app/
│   └── main.py
│
├── data/
│   └── processed/
│
├── documents/
│   ├── raw/
│   └── extracted/
│
├── evaluation/
│   └── rag/
│
├── frontend/
│   └── streamlit_app.py
│
├── screenshots/
│
├── src/
│   ├── data_preprocessing.py
│   ├── data_analysis.py
│   ├── database.py
│   ├── database_queries.py
│   ├── check_data_split.py
│   ├── visualize_images.py
│   │
│   └── rag/
│       ├── extract_pdfs.py
│       ├── clean_text.py
│       ├── chunk_text.py
│       ├── create_embeddings.py
│       ├── create_faiss_index.py
│       ├── retrieve_chunks.py
│       └── rag_pipeline.py
│
├── .gitignore
├── requirements.txt
└── README.md
```

The `data/raw/`, `documents/raw/`, and generated `documents/extracted/` directories are created locally as needed. Their contents are not distributed with the repository.

13. Limitations

- This project is an educational and research prototype, not a clinically validated system.
- Dataset coverage is limited to the available source data.
- The RAG assistant depends on the quality and coverage of its reference documents.
- Generated answers may be incomplete or incorrect.
- Automated retrieval and citation checks do not replace expert clinical review.
- Dataset and reference documents must be used according to their respective licenses and terms.

14. Disclaimer

PrenatalCare-AI is intended solely for educational and research purposes. It does not provide medical advice, pregnancy diagnosis, clinical monitoring, or treatment recommendations.

Always consult qualified healthcare professionals and authoritative clinical guidelines for medical decisions.
