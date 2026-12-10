
import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src.database_queries import (
    get_connection,
    get_all_centers,
    get_patients_by_center,
    get_images_by_patient,
    get_images_by_plane,
    get_database_statistics
)


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]


# ==========================================
# RAG MODULE CONFIGURATION
# ==========================================

RAG_DIR = BASE_DIR / "src" / "rag"

sys.path.insert(0, str(RAG_DIR))

import rag_pipeline

# RAG resources load only when the first
# question is submitted.
rag_resources = None


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


def get_rag_resources():
    global rag_resources

    if rag_resources is None:
        rag_resources = rag_pipeline.load_resources()

    return rag_resources


# ==========================================
# INITIALIZE FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title="PrenatalCare-AI API",
    description=(
        "Backend API for fetal ultrasound image analysis "
        "and RAG-based research assistance"
    ),
    version="1.1.0"
)


# ==========================================
# DATABASE API ENDPOINTS
# ==========================================

@app.get("/")
def home():
    return {
        "message": "Welcome to PrenatalCare-AI API",
        "status": "Running"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "application": "PrenatalCare-AI"
    }


# Get all centres
@app.get("/centers")
def get_centers():
    centers = get_all_centers()

    return [
        {
            "center_id": row[0],
            "center_name": row[1]
        }
        for row in centers
    ]


# Get patients from a specific centre
@app.get("/centers/{center_name}/patients")
def get_center_patients(center_name: str):

    patients = get_patients_by_center(center_name)

    if not patients:
        raise HTTPException(
            status_code=404,
            detail="Centre not found or no patients available"
        )

    return [
        {
            "patient_id": row[0],
            "patient_num": row[1],
            "center_name": row[2]
        }
        for row in patients
    ]


# Get images belonging to a patient
@app.get("/centers/{center_name}/patients/{patient_num}/images")
def get_patient_images(center_name: str, patient_num: int):

    images = get_images_by_patient(center_name, patient_num)

    if not images:
        raise HTTPException(
            status_code=404,
            detail="No images found for this patient"
        )

    return [
        {
            "image_id": row[0],
            "patient_num": row[1],
            "center_name": row[2],
            "plane": row[3],
            "train": row[4],
            "image_path": row[5],
            "image_url": f"/images/{row[0]}/file"
        }
        for row in images
    ]


# Get images by ultrasound plane
@app.get("/images/plane/{plane}")
def get_plane_images(plane: str):

    images = get_images_by_plane(plane)

    if not images:
        raise HTTPException(
            status_code=404,
            detail="No images found for this ultrasound plane"
        )

    return [
        {
            "image_id": row[0],
            "patient_num": row[1],
            "center_name": row[2],
            "plane": row[3],
            "image_path": row[4]
        }
        for row in images
    ]


# Get database statistics
@app.get("/statistics")
def get_statistics():

    stats = get_database_statistics()

    return {
        "total_centers": stats["Total Centers"],
        "total_patients": stats["Total Patients"],
        "total_images": stats["Total Images"],

        "images_by_plane": [
            {"plane": plane, "count": count}
            for plane, count in stats["Images by Plane"]
        ],

        "images_by_center": [
            {"center": center, "count": count}
            for center, count in stats["Images by Center"]
        ]
    }


# ==========================================
# DISPLAY ACTUAL ULTRASOUND IMAGE
# ==========================================

@app.get("/images/{image_id}/file")
def get_image_file(image_id: int):

    conn = get_connection()
    cursor = conn.cursor()

    try:
        cursor.execute(
            "SELECT image_path FROM images WHERE image_id = ?",
            (image_id,)
        )

        result = cursor.fetchone()

    finally:
        conn.close()

    if result is None:
        raise HTTPException(
            status_code=404,
            detail="Image not found"
        )

    stored_path = Path(result[0])

    # Resolve relative paths from the project root.
    # Absolute paths remain supported for older databases.
    if stored_path.is_absolute():
        image_path = stored_path
    else:
        image_path = BASE_DIR / stored_path

    if not image_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Image file does not exist"
        )

    return FileResponse(
        path=image_path,
        media_type="image/png",
        filename=image_path.name,
        content_disposition_type="inline"
    )


# ==========================================
# RAG QUESTION-ANSWERING ENDPOINT
# ==========================================

@app.post("/ask")
def ask_question(request: AskRequest):

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Please enter a valid question."
        )

    try:

        # Step 1: Load RAG resources
        chunks, metadata, index, embedding_model = (
            get_rag_resources()
        )

        # Step 2: Retrieve relevant research passages
        results = rag_pipeline.retrieve_for_question(
            question,
            chunks,
            metadata,
            index,
            embedding_model
        )

        if not results:
            raise HTTPException(
                status_code=404,
                detail="No relevant research passages found."
            )

        # Step 3: Generate an answer
        answer = rag_pipeline.generate_answer(
            question,
            results
        )

        # Step 4: Prepare source references
        sources = []

        for i, result in enumerate(results, start=1):

            sources.append({
                "source_id": f"S{i}",
                "source": result["source"],
                "page": result["page"],
                "chunk_id": result["chunk_id"],
                "similarity_score": result.get(
                    "similarity_score", 0.0
                )
            })

        # Step 5: Return response
        return {
            "question": question,
            "answer": answer,
            "sources": sources
        }

    except HTTPException:
        raise

    except Exception as error:

        print(f"RAG Error: {error}")

        raise HTTPException(
            status_code=503,
            detail=(
                "RAG service unavailable. "
                "Check the embedding resources and Ollama service."
            )
        )
