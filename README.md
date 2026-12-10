PrenatalCare-AI



AI-Assisted Prenatal Ultrasound Research Platform



PrenatalCare-AI is an educational and research prototype that combines fetal ultrasound dataset exploration with a document-grounded Retrieval-Augmented Generation (RAG) assistant for antenatal-care information.



It integrates data preprocessing, exploratory analysis, image exploration, SQLite database management, a FastAPI backend, a Streamlit dashboard, and document-based information retrieval using a locally hosted language model.



IMPORTANT:

This project is intended for educational and research purposes only. It is not a clinically validated medical system and must not be used for pregnancy diagnosis, monitoring, or treatment decisions.





1\. PROJECT MODULES



1.1 Fetal Ultrasound Data Analysis Platform



\- Fetal ultrasound metadata preprocessing and validation

\- Ultrasound image exploration and analysis

\- Patient and image record management

\- Analysis of ultrasound planes and dataset distributions

\- SQLite database integration

\- FastAPI backend and Streamlit dashboard



1.2 Prenatal Care RAG Assistant



\- PDF text extraction and cleaning

\- Text chunking and semantic embeddings

\- FAISS-based similarity search

\- Local language model integration using Ollama

\- Source-based citations in generated responses





2\. TECHNOLOGY STACK



Programming Language: Python



Data Analysis: Pandas, NumPy, Matplotlib, Seaborn



Image Processing: OpenCV



Database: SQLite



Backend: FastAPI, Uvicorn



Frontend: Streamlit, Plotly



Retrieval: Sentence Transformers, FAISS



Language Model: Qwen 2.5 3B through Ollama





3\. DATASET



The ultrasound component uses the public dataset:



Maternal fetal ultrasound planes from low-resource imaging settings in five African countries



Dataset URL:

https://zenodo.org/records/7540448



DOI:

https://doi.org/10.5281/zenodo.7540448



Countries: Algeria, Egypt, Ghana, Malawi, and Uganda.



Image categories: Abdomen, Brain, Femur, and Thorax.



Processed metadata in this project: 450 records.



Dataset Citation:



Sendra-Balcells, C. et al. (2023). Maternal fetal ultrasound planes from low-resource imaging settings in five African countries (Version 1.0) \[Data set]. Zenodo. https://doi.org/10.5281/zenodo.7540448



Download the dataset separately and extract it into:



data/raw/Zenodo\_dataset/



The original ultrasound dataset is not included in this repository. Follow the dataset record's license, citation, and usage requirements.





4\. PREREQUISITES



\- Python installed and available through the command line

\- Git

\- The ultrasound dataset downloaded separately

\- Ollama installed for the RAG assistant

\- Reference PDF documents obtained from their official sources and permitted for processing





5\. PROJECT INSTALLATION



Step 1: Clone the repository



git clone https://github.com/priyamurali382005-jpg/-PrenatalCare-AI.git PrenatalCare-AI



cd PrenatalCare-AI



Step 2: Create a virtual environment



python -m venv .venv



Step 3: Activate the environment on Windows



.venv\\Scripts\\activate



Step 4: Install dependencies



python -m pip install --upgrade pip



pip install -r requirements.txt





6\. DATA PREPROCESSING



Download and extract the ultrasound dataset into:



data/raw/Zenodo\_dataset/



Run the preprocessing script from the project root:



python src\\data\_preprocessing.py



This script validates the metadata and image paths and generates the processed metadata required by the application.





7\. DATABASE SETUP



Create the SQLite database:



python src\\database.py



The database is generated locally and is not included in the repository.





8\. RUNNING THE APPLICATION



8.1 FastAPI Backend



Start the backend:



python -m uvicorn app.main:app --host 127.0.0.1 --port 8000



API health endpoint:



http://127.0.0.1:8000/health



8.2 Streamlit Dashboard



Open a second terminal, activate the virtual environment, and run:



.venv\\Scripts\\activate



streamlit run frontend\\streamlit\_app.py



Keep the FastAPI backend running while using the dashboard.





9\. RAG ASSISTANT SETUP



Obtain the reference PDF documents from their official sources and place permitted copies in:



documents/raw/



Run the following scripts from the project root, in this order:



python src\\rag\\extract\_pdfs.py



python src\\rag\\clean\_text.py



python src\\rag\\chunk\_text.py



python src\\rag\\create\_embeddings.py



python src\\rag\\create\_faiss\_index.py



These scripts generate the extracted text, cleaned text, chunks, embeddings, and FAISS index locally.



The source PDFs and generated document contents are not included in this repository. Do not redistribute copyrighted documents or extracted contents unless their terms permit it.





10\. LOCAL LANGUAGE MODEL SETUP



Install Ollama separately:



https://ollama.com/



Download the model:



ollama pull qwen2.5:3b



Ensure the Ollama service is running before using the RAG assistant.





11\. EVALUATION



The project includes scripts for evaluating document retrieval and RAG responses.



Run:



python src\\rag\\evaluate\_rag\_answers.py



Automated checks include citation formatting and source/page validation.



These checks do not establish factual completeness, clinical correctness, or medical safety. They are technical evaluation checks only.





12\. PROJECT STRUCTURE



PrenatalCare-AI/



&#x20;   app/

&#x20;       main.py



&#x20;   data/

&#x20;       processed/



&#x20;   documents/

&#x20;       raw/



&#x20;   evaluation/

&#x20;       rag/



&#x20;   frontend/

&#x20;       streamlit\_app.py



&#x20;   screenshots/



&#x20;   src/

&#x20;       data\_preprocessing.py

&#x20;       data\_analysis.py

&#x20;       database.py

&#x20;       database\_queries.py

&#x20;       check\_data\_split.py



&#x20;       rag/

&#x20;           extract\_pdfs.py

&#x20;           clean\_text.py

&#x20;           chunk\_text.py

&#x20;           create\_embeddings.py

&#x20;           create\_faiss\_index.py

&#x20;           retrieve\_chunks.py

&#x20;           rag\_pipeline.py



&#x20;   .gitignore

&#x20;   requirements.txt

&#x20;   README.md





13\. LIMITATIONS



\- This project is an educational and research prototype, not a clinically validated system.

\- Dataset coverage is limited to the available source data.

\- The RAG assistant depends on the quality and coverage of its reference documents.

\- Generated answers may be incomplete or incorrect.

\- Automated retrieval and citation checks do not replace expert clinical review.

\- Dataset and reference documents must be used according to their respective licenses and terms.





14\. DISCLAIMER



PrenatalCare-AI is intended solely for educational and research purposes. It does not provide medical advice, pregnancy diagnosis, clinical monitoring, or treatment recommendations.



Always consult qualified healthcare professionals and authoritative clinical guidelines for medical decisions.

