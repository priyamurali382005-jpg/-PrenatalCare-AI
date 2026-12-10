
import sqlite3
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Database location
DB_PATH = BASE_DIR / "data" / "prenatalcare.db"


# Create database connection
def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


# Get all centres
def get_all_centers():
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT center_id, center_name
        FROM centers
        ORDER BY center_name
    """)

    centers = cursor.fetchall()

    conn.close()

    return centers


# Get patients by centre
def get_patients_by_center(center_name):
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT p.patient_id, p.patient_num, c.center_name
        FROM patients p
        JOIN centers c
            ON p.center_id = c.center_id
        WHERE c.center_name = ?
        ORDER BY p.patient_num
    """, (center_name,))

    patients = cursor.fetchall()

    conn.close()

    return patients


# Get images by patient
def get_images_by_patient(center_name, patient_num):
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT
            i.image_id,
            p.patient_num,
            c.center_name,
            i.plane,
            i.train,
            i.image_path
        FROM images i
        JOIN patients p
            ON i.patient_id = p.patient_id
        JOIN centers c
            ON p.center_id = c.center_id
        WHERE c.center_name = ?
        AND p.patient_num = ?
        ORDER BY i.plane
    """, (center_name, patient_num))

    images = cursor.fetchall()

    conn.close()

    return images


# Get images by ultrasound plane
def get_images_by_plane(plane):
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT
            i.image_id,
            p.patient_num,
            c.center_name,
            i.plane,
            i.image_path
        FROM images i
        JOIN patients p
            ON i.patient_id = p.patient_id
        JOIN centers c
            ON p.center_id = c.center_id
        WHERE i.plane = ?
        ORDER BY c.center_name, p.patient_num
    """, (plane,))

    images = cursor.fetchall()

    conn.close()

    return images


# Get overall database statistics
def get_database_statistics():
    conn = get_connection()
    cursor = conn.cursor()

    statistics = {}

    cursor.execute("SELECT COUNT(*) FROM centers")
    statistics["Total Centers"] = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM patients")
    statistics["Total Patients"] = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM images")
    statistics["Total Images"] = cursor.fetchone()[0]

    cursor.execute("""
        SELECT plane, COUNT(*)
        FROM images
        GROUP BY plane
        ORDER BY plane
    """)

    statistics["Images by Plane"] = cursor.fetchall()

    cursor.execute("""
        SELECT c.center_name, COUNT(i.image_id)
        FROM centers c
        LEFT JOIN patients p
            ON c.center_id = p.center_id
        LEFT JOIN images i
            ON p.patient_id = i.patient_id
        GROUP BY c.center_name
        ORDER BY c.center_name
    """)

    statistics["Images by Center"] = cursor.fetchall()

    conn.close()

    return statistics




if __name__ == "__main__":

    stats = get_database_statistics()

    print("\n========== DATABASE STATISTICS ==========")

    print("Total Centers:", stats["Total Centers"])
    print("Total Patients:", stats["Total Patients"])
    print("Total Images:", stats["Total Images"])

    print("\nImages by Plane:")
    for plane, count in stats["Images by Plane"]:
        print(plane, ":", count)

    print("\nImages by Center:")
    for center, count in stats["Images by Center"]:
        print(center, ":", count)

    print("\n=========================================")
