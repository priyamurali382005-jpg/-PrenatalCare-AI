
import plotly.express as px
import streamlit as st
import requests


# --------------------------------------------------
# 1. Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="PrenatalCare-AI",
    page_icon="🤰",
    layout="wide"
)

# FastAPI backend URL
API_URL = "http://127.0.0.1:8000"


# --------------------------------------------------
# 2. Application title
# --------------------------------------------------

st.title("PrenatalCare-AI")
st.subheader("Fetal Ultrasound Analysis Dashboard")

st.write(
    "Select a healthcare centre and patient "
    "to view their ultrasound images."
)


# --------------------------------------------------
# 3. Backend connection and dashboard
# --------------------------------------------------

try:

    # Check backend connection
    response = requests.get(
        f"{API_URL}/health",
        timeout=5
    )

    response.raise_for_status()

    st.success("Backend connected successfully!")

    # --------------------------------------------------
    # 4. Dataset overview
    # --------------------------------------------------

    st.header("Dataset Overview")

    stats_response = requests.get(
        f"{API_URL}/statistics",
        timeout=5
    )

    stats_response.raise_for_status()

    stats = stats_response.json()

    # Display dataset metrics
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Healthcare Centres",
            stats["total_centers"]
        )

    with col2:
        st.metric(
            "Total Patients",
            stats["total_patients"]
        )

    with col3:
        st.metric(
            "Total Ultrasound Images",
            stats["total_images"]
        )

    # --------------------------------------------------
    # 5. Images by ultrasound plane
    # --------------------------------------------------

    st.subheader("Images by Ultrasound Plane")

    plane_data = {
        item["plane"]: item["count"]
        for item in stats["images_by_plane"]
    }

    fig = px.bar(
        x=list(plane_data.keys()),
        y=list(plane_data.values()),
        text=list(plane_data.values()),
        labels={
            "x": "Ultrasound Plane",
            "y": "Number of Images"
        },
        title="Distribution of Ultrasound Images"
    )

    fig.update_traces(
        textposition="outside"
    )

    fig.update_layout(
        yaxis=dict(
            title="Number of Images",
            range=[0, 150],
            dtick=25
        ),
        xaxis_title="Ultrasound Plane",
        showlegend=False
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )

    # --------------------------------------------------
    # 6. Images by healthcare centre
    # --------------------------------------------------

    st.subheader("Images by Healthcare Centre")

    center_data = {
        item["center"]: item["count"]
        for item in stats["images_by_center"]
    }

    center_fig = px.bar(
        x=list(center_data.keys()),
        y=list(center_data.values()),
        text=list(center_data.values()),
        labels={
            "x": "Healthcare Centre",
            "y": "Number of Images"
        },
        title="Ultrasound Images Across Healthcare Centres"
    )

    center_fig.update_traces(
        textposition="outside"
    )

    center_fig.update_layout(
        yaxis_title="Number of Images",
        xaxis_title="Healthcare Centre",
        showlegend=False
    )

    st.plotly_chart(
        center_fig,
        width="stretch"
    )

    # --------------------------------------------------
    # 7. Fetch healthcare centres
    # --------------------------------------------------

    response = requests.get(
        f"{API_URL}/centers",
        timeout=5
    )

    response.raise_for_status()

    centers = response.json()

    if centers:

        center_names = [
            center["center_name"]
            for center in centers
        ]

        # Healthcare centre selection
        selected_center = st.selectbox(
            "Select Healthcare Centre",
            options=center_names
        )

        st.write("Selected Centre:", selected_center)

        # --------------------------------------------------
        # 8. Fetch patients
        # --------------------------------------------------

        response = requests.get(
            f"{API_URL}/centers/{selected_center}/patients",
            timeout=5
        )

        response.raise_for_status()

        patients = response.json()

        if patients:

            patient_numbers = [
                patient["patient_num"]
                for patient in patients
            ]

            # Patient selection
            selected_patient = st.selectbox(
                "Select Patient",
                options=patient_numbers
            )

            st.write("Selected Patient:", selected_patient)

            # --------------------------------------------------
            # 9. Fetch ultrasound images
            # --------------------------------------------------

            response = requests.get(
                f"{API_URL}/centers/{selected_center}/patients/{selected_patient}/images",
                timeout=10
            )

            response.raise_for_status()

            images = response.json()

            if images:

                # --------------------------------------------------
                # 10. Patient image summary
                # --------------------------------------------------

                st.subheader("Patient Image Summary")

                available_planes = sorted({
                    image["plane"]
                    for image in images
                })

                summary_col1, summary_col2 = st.columns(2)

                with summary_col1:
                    st.metric(
                        "Total Ultrasound Images",
                        len(images)
                    )

                with summary_col2:
                    st.metric(
                        "Available Ultrasound Planes",
                        len(available_planes)
                    )

                st.write(
                    "Available Planes:",
                    ", ".join(available_planes)
                )

                # --------------------------------------------------
                # 11. Display ultrasound images
                # --------------------------------------------------

                st.subheader("Patient Ultrasound Images")

                columns = st.columns(2)

                for index, image in enumerate(images):

                    with columns[index % 2]:

                        st.markdown(
                            f"**{image['plane']}**"
                        )

                        image_response = requests.get(
                            f"{API_URL}{image['image_url']}",
                            timeout=10
                        )

                        image_response.raise_for_status()

                        st.image(
                            image_response.content,
                            caption=f"Image ID: {image['image_id']}",
                            width="stretch"
                        )

            else:
                st.warning("No ultrasound images found.")

        else:
            st.warning(
                "No patients found for this healthcare centre."
            )

    else:
        st.warning("No healthcare centres found.")

    # --------------------------------------------------
    # 12. AI Research Assistant (RAG Integration)
    # --------------------------------------------------

    st.divider()

    st.header("AI Research Assistant")

    st.write(
        "Ask questions about fetal ultrasound, "
        "pregnancy guidelines, and antenatal care. "
        "Answers are generated using retrieved research documents."
    )

    st.info(
        "This assistant provides educational research information "
        "and is not a substitute for professional medical advice."
    )

    # Question input form
    with st.form("rag_question_form"):

        user_question = st.text_area(
            "Enter your question",
            placeholder=(
                "Example: When should the first-trimester "
                "ultrasound scan be performed?"
            ),
            height=100
        )

        submit_question = st.form_submit_button(
            "Ask AI Assistant",
            type="primary"
        )

    # Process submitted question
    if submit_question:

        if not user_question.strip():

            st.warning("Please enter a question first.")

        else:

            try:

                with st.spinner(
                    "Searching research documents and generating your answer..."
                ):

                    rag_response = requests.post(
                        f"{API_URL}/ask",
                        json={
                            "question": user_question.strip()
                        },
                        timeout=240
                    )

                    rag_response.raise_for_status()

                    rag_data = rag_response.json()

                # Display generated answer
                st.subheader("Generated Answer")

                st.markdown(rag_data["answer"])

                # Display retrieved sources
                st.subheader("Research Sources")

                sources = rag_data.get("sources", [])

                if sources:

                    for source in sources:

                        source_id = source["source_id"]

                        with st.expander(
                            f"{source_id} - {source['source']} "
                            f"(Page {source['page']})"
                        ):

                            st.write(
                                "**Document:**",
                                source["source"]
                            )

                            st.write(
                                "**PDF Page:**",
                                source["page"]
                            )

                            st.write(
                                "**Chunk ID:**",
                                source["chunk_id"]
                            )

                            st.write(
                                "**Similarity Score:**",
                                round(
                                    source.get(
                                        "similarity_score", 0.0
                                    ),
                                    4
                                )
                            )

                else:

                    st.warning(
                        "No research sources were returned."
                    )

            except requests.exceptions.RequestException as error:

                st.error(
                    f"Unable to get an answer from the RAG service: {error}"
                )

            except (KeyError, ValueError) as error:

                st.error(
                    f"Unexpected response from the RAG service: {error}"
                )


# --------------------------------------------------
# 13. Backend error handling
# --------------------------------------------------

except requests.exceptions.RequestException as error:

    st.error(f"Backend connection error: {error}")
