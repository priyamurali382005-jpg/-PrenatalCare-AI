
import sqlite3
import pandas as pd
from pathlib import Path


# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Database location
DB_PATH = BASE_DIR / "data" / "prenatalcare.db"

# Metadata CSV location
CSV_PATH = BASE_DIR / "data" / "processed" / "cleaned_metadata.csv"


# Create database connection
def create_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(DB_PATH)

    # Enable foreign key enforcement
    conn.execute("PRAGMA foreign_keys = ON")

    return conn


# Create database
def create_database():
    conn = create_connection()
    conn.close()

    print("SQLite database created successfully!")


# Create database tables
def create_tables():
    conn = create_connection()
    cursor = conn.cursor()

    # Centres table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS centers (
            center_id INTEGER PRIMARY KEY AUTOINCREMENT,
            center_name TEXT UNIQUE NOT NULL
        )
    """)

    # Patients table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS patients (
            patient_id INTEGER PRIMARY KEY AUTOINCREMENT,
            center_id INTEGER NOT NULL,
            patient_num INTEGER NOT NULL,

            FOREIGN KEY (center_id)
                REFERENCES centers(center_id),

            UNIQUE(center_id, patient_num)
        )
    """)

    # Images table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS images (
            image_id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id INTEGER NOT NULL,
            plane TEXT NOT NULL,
            train INTEGER,
            image_path TEXT,

            FOREIGN KEY (patient_id)
                REFERENCES patients(patient_id)
        )
    """)

    # Prevent duplicate images for the same patient and plane.
    # Also applies to an images table created by an earlier version.
    cursor.execute("""
        CREATE UNIQUE INDEX IF NOT EXISTS idx_images_patient_plane
        ON images(patient_id, plane)
    """)

    conn.commit()
    conn.close()

    print("Database tables created successfully!")


# Import metadata from CSV into SQLite
def import_metadata():
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"Metadata CSV not found: {CSV_PATH}")

    df = pd.read_csv(CSV_PATH)

    conn = create_connection()
    cursor = conn.cursor()

    try:
        # Insert centres
        centers = df["Center"].dropna().unique()

        for center in centers:
            cursor.execute(
                """
                INSERT OR IGNORE INTO centers (center_name)
                VALUES (?)
                """,
                (center,)
            )

        # Insert patients
        for _, row in df.iterrows():
            cursor.execute(
                """
                INSERT OR IGNORE INTO patients
                (center_id, patient_num)
                VALUES (
                    (
                        SELECT center_id
                        FROM centers
                        WHERE center_name = ?
                    ),
                    ?
                )
                """,
                (
                    row["Center"],
                    int(row["Patient_num"])
                )
            )

        # Insert images
        for _, row in df.iterrows():
            cursor.execute(
                """
                INSERT OR IGNORE INTO images
                (patient_id, plane, train, image_path)
                VALUES (
                    (
                        SELECT p.patient_id
                        FROM patients p
                        JOIN centers c
                            ON p.center_id = c.center_id
                        WHERE c.center_name = ?
                        AND p.patient_num = ?
                    ),
                    ?, ?, ?
                )
                """,
                (
                    row["Center"],
                    int(row["Patient_num"]),
                    row["Plane"],
                    int(row["Train"]),
                    row["Image_Path"]
                )
            )

        conn.commit()

        print("Metadata imported successfully!")

    except Exception:
        conn.rollback()
        raise

    finally:
        conn.close()


# Main execution
if __name__ == "__main__":
    create_database()
    create_tables()
    import_metadata()
