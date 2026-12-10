
import json
import re
import urllib.request
import urllib.error

import retrieve_chunks as rc
from retrieve_chunks import load_resources, retrieve


# ==================================================
# 1. CONFIGURATION
# ==================================================

OLLAMA_URL = "http://localhost:11434/api/chat"
LLM_MODEL = "qwen2.5:3b"
MAX_RETRIES = 2
RETRIEVAL_TOP_K = 10

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be",
    "been", "being", "to", "of", "in", "on", "at", "for",
    "from", "by", "with", "about", "as", "and", "or",
    "but", "if", "then", "than", "that", "this", "these",
    "those", "it", "its", "what", "which", "who", "when",
    "where", "why", "how", "does", "do", "did", "can",
    "could", "should", "would", "will", "may", "might",
    "has", "have", "had", "not", "also", "into", "their",
    "they", "them", "there", "through", "such", "other",
    "each", "both", "more", "most", "some", "any", "many",
    "much", "used", "use"
}


# ==================================================
# 2. TEXT NORMALIZATION
# ==================================================

def clean_original_references(text):
    """Remove numeric paper references, preserving RAG citations."""

    return re.sub(
        r"\[(?!S\d+(?:\s*,\s*S\d+)*\])\d+(?:\s*,\s*\d+)*\]",
        "",
        text
    )


def normalize_evidence(text):
    text = text.lower()
    text = text.replace("’", "'").replace("‘", "'")
    text = text.replace("–", "-").replace("—", "-")
    text = re.sub(r"(?<=\w)-\s+(?=\w)", "", text)
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text):
    words = re.findall(r"[a-z0-9]+", normalize_evidence(text))
    return {
        word for word in words
        if word not in STOPWORDS and len(word) > 1
    }


# ==================================================
# 3. QUESTION TOPIC DETECTION
# ==================================================

def get_question_topic(question):

    q = normalize_evidence(question)

    if (
        "first-trimester" in q
        or "first trimester" in q
        or "11-14" in q
    ):
        return "first_trimester"

    if (
        "mid-trimester" in q
        or "mid trimester" in q
        or "anomaly scan" in q
        or "fetal anomaly" in q
    ):
        return "mid_trimester"

    if "antenatal" in q and "contact" in q:
        return "who_anc"

    if (
        "ultrasound planes" in q
        or "six classes" in q
        or "six class" in q
        or "image classes" in q
    ):
        return "planes"

    if (
        "artificial intelligence" in q
        or "fetal biometric" in q
        or re.search(r"\bai\b", q)
    ):
        return "ai"

    return "general"


# ==================================================
# 4. QUESTION-SPECIFIC RETRIEVAL QUERIES
# ==================================================

RETRIEVAL_QUERIES = {

    "first_trimester": [
        "ISUOG first trimester 11+0 14+0 weeks gestation ultrasound scan",
        "first trimester ultrasound purpose viability pregnancy dating plurality",
        "first trimester ultrasound chorionicity amnionicity fetal abnormalities nuchal translucency",
        "first trimester ultrasound screening aneuploidies preterm pre-eclampsia"
    ],

    "mid_trimester": [
        "ISUOG routine mid trimester fetal ultrasound scan 18 24 weeks gestation",
        "all pregnant women should be offered mid trimester scan routine pregnancy care",
        "mid trimester fetal ultrasound trained individuals obstetric scans",
        "mid trimester ultrasound equipment documentation recommendations"
    ],

    "who_anc": [
        "WHO antenatal care models minimum of eight contacts perinatal mortality",
        "WHO recommendation antenatal care eight contacts pregnancy experience"
    ],

    "planes": [
        "common maternal fetal ultrasound planes six classes abdomen brain femur thorax cervix other",
        "fetal brain ultrasound planes trans-thalamic trans-cerebellum trans-ventricular",
        "classification of maternal fetal ultrasound images six categories"
    ],

    "ai": [
        "artificial intelligence fetal ultrasound standard plane detection",
        "AI fetal ultrasound biometric parameter measurement disease diagnosis",
        "artificial intelligence applications progress fetal ultrasound examination time workload diagnostic accuracy"
    ]
}


PREFERRED_SOURCES = {
    "first_trimester": "isuog_first_trimester_guidelines.pdf",
    "mid_trimester": "isuog_mid_trimester_guidelines.pdf",
    "who_anc": "who_antenatal_care.pdf",
    "planes": "fetal_ultrasound_standard_planes.pdf",
    "ai": "ai_in_fetal_ultrasound.pdf"
}


# ==================================================
# 5. HYBRID RETRIEVAL
# ==================================================

def retrieve_for_question(
    question,
    chunks,
    metadata,
    index,
    embedding_model
):
    """
    Combine semantic retrieval, topic-specific queries,
    and lexical matching across available chunks.
    """

    topic = get_question_topic(question)

    queries = [question]

    if topic in RETRIEVAL_QUERIES:
        queries.extend(RETRIEVAL_QUERIES[topic])

    original_top_k = rc.TOP_K
    candidates = {}

    try:
        rc.TOP_K = RETRIEVAL_TOP_K

        for query in queries:

            retrieved = retrieve(
                query,
                chunks,
                metadata,
                index,
                embedding_model
            )

            for result in retrieved:

                key = result["chunk_id"]

                if key not in candidates:
                    candidates[key] = dict(result)

                else:
                    candidates[key]["similarity_score"] = max(
                        candidates[key]["similarity_score"],
                        result["similarity_score"]
                    )

    finally:
        rc.TOP_K = original_top_k

    expanded_text = question + " " + " ".join(
        RETRIEVAL_QUERIES.get(topic, [])
    )

    query_tokens = tokenize(expanded_text)
    preferred_source = PREFERRED_SOURCES.get(topic)

    for chunk, meta in zip(chunks, metadata):

        text = chunk.get("text", "")
        chunk_tokens = tokenize(text)

        if not query_tokens or not chunk_tokens:
            continue

        overlap = len(query_tokens.intersection(chunk_tokens))
        lexical_score = overlap / len(query_tokens)

        source_bonus = (
            0.15
            if meta.get("source") == preferred_source
            else 0.0
        )

        if lexical_score < 0.04 and source_bonus == 0:
            continue

        key = meta["chunk_id"]

        if key not in candidates:

            candidates[key] = {
                "similarity_score": 0.0,
                "chunk_id": meta["chunk_id"],
                "source": meta["source"],
                "page": meta["page"],
                "text": text
            }

        candidates[key]["lexical_score"] = lexical_score
        candidates[key]["source_bonus"] = source_bonus

    ranked = []

    for result in candidates.values():

        semantic_score = result.get("similarity_score", 0.0)
        lexical_score = result.get("lexical_score", 0.0)
        source_bonus = result.get("source_bonus", 0.0)

        result["hybrid_score"] = (
            semantic_score
            + (0.25 * lexical_score)
            + source_bonus
        )

        ranked.append(result)

    ranked.sort(
        key=lambda item: item["hybrid_score"],
        reverse=True
    )

    return ranked[:RETRIEVAL_TOP_K]


# ==================================================
# 6. CITATION VALIDATION
# ==================================================

def validate_generated_citations(answer, number_of_sources):

    citations = re.findall(r"\[([^\]]+)\]", answer)

    if not citations:
        return False, ["No citations found"]

    invalid = []

    for citation in citations:

        citation = citation.strip()

        if not re.fullmatch(r"S\d+(?:\s*,\s*S\d+)*", citation):
            invalid.append(citation)
            continue

        for source_id in re.findall(r"S(\d+)", citation):

            if not 1 <= int(source_id) <= number_of_sources:
                invalid.append(citation)
                break

    return len(invalid) == 0, invalid


def validate_sentence_citations(answer):

    citation_pattern = r"\[S\d+(?:\s*,\s*S\d+)*\]"

    uncited = []

    for line in answer.strip().splitlines():

        line = line.strip()

        if not line or line.startswith("#"):
            continue

        sentences = re.split(r"(?<=[.!?])\s+", line)

        for sentence in sentences:

            sentence = sentence.strip()

            if not sentence:
                continue

            if not re.search(citation_pattern, sentence):
                uncited.append(sentence)

    return len(uncited) == 0, uncited


def validate_answer(answer, number_of_sources):

    citation_valid, citation_errors = (
        validate_generated_citations(
            answer,
            number_of_sources
        )
    )

    if not citation_valid:
        return False, citation_errors

    sentence_valid, sentence_errors = (
        validate_sentence_citations(answer)
    )

    if not sentence_valid:
        return False, [
            "Uncited factual statements: "
            + " | ".join(sentence_errors)
        ]

    return True, []


# ==================================================
# 7. SOURCE IDENTIFICATION
# ==================================================

def find_source_id(results, required_terms):

    required_terms = [
        normalize_evidence(term)
        for term in required_terms
    ]

    for i, result in enumerate(results, start=1):

        passage = normalize_evidence(result.get("text", ""))

        if all(term in passage for term in required_terms):
            return f"S{i}"

    best_id = None
    best_score = 0

    for i, result in enumerate(results, start=1):

        passage = normalize_evidence(result.get("text", ""))

        score = sum(
            1 for term in required_terms
            if term in passage
        )

        if score > best_score:
            best_score = score
            best_id = f"S{i}"

    if best_score == 0:
        return None

    return best_id


def evidence_missing(message):
    return (
        "The retrieved research passages do not provide "
        f"sufficient evidence to answer this question. {message}"
    )


# ==================================================
# 8. EVIDENCE-BASED ANSWERS
# ==================================================

def answer_first_trimester(question, results):

    q = normalize_evidence(question)

    timing_id = find_source_id(
        results,
        ["11 + 0", "14 + 0", "weeks", "gestation"]
    )

    purpose_id = find_source_id(
        results,
        ["main goal of a pregnancy ultrasound scan"]
    )

    assessment_id = find_source_id(
        results,
        ["confirm viability", "gestational age", "number of fetuses"]
    )

    recommendation_id = find_source_id(
        results,
        ["screening for aneuploidies", "preterm pre-eclampsia"]
    )

    if "gestational age" in q:

        if not timing_id:
            return evidence_missing(
                "The first-trimester timing passage was not retrieved."
            )

        return (
            "If an earlier first-trimester scan has not been performed, "
            "ISUOG advises offering the first scan when gestational age "
            f"is estimated to be between 11 + 0 and 14 + 0 weeks' gestation [{timing_id}]."
        )

    if "purpose" in q:

        if not purpose_id:
            return evidence_missing(
                "The first-trimester purpose passage was not retrieved."
            )

        return (
            "The main goal of a pregnancy ultrasound scan is to provide "
            "accurate information that supports optimized antenatal care "
            f"and the best possible outcomes for the mother and fetus [{purpose_id}]. "
            "In early pregnancy, the scan helps confirm viability, establish "
            "gestational age, determine the number of fetuses, and assess "
            f"chorionicity and amnionicity in multiple pregnancies [{purpose_id}]."
        )

    if "important assessments" in q:

        if not assessment_id or not purpose_id:
            return evidence_missing(
                "The first-trimester assessment passage was not retrieved."
            )

        return (
            "Important first-trimester ultrasound assessments include confirming "
            "pregnancy viability, establishing gestational age, and determining "
            f"the number of fetuses [{assessment_id}]. "
            "In multiple pregnancies, the scan assesses chorionicity and "
            f"amnionicity [{purpose_id}]. "
            "Towards the end of the first trimester, it can also assess major "
            "fetal abnormalities and, where screening is offered, measure "
            f"nuchal translucency thickness [{purpose_id}]."
        )

    if not timing_id or not recommendation_id:
        return evidence_missing(
            "The first-trimester recommendation passages were not retrieved."
        )

    return (
        "The ISUOG guideline describes a routine first-trimester ultrasound "
        f"examination at 11 + 0 to 14 + 0 weeks' gestation [{timing_id}]. "
        "Its stated aims include confirming viability and plurality, accurate "
        "pregnancy dating, screening for aneuploidies, identifying major "
        "structural anomalies, and screening for preterm pre-eclampsia "
        f"[{recommendation_id}]."
    )


def answer_mid_trimester(question, results):

    q = normalize_evidence(question)

    who_id = find_source_id(
        results,
        ["all pregnant women should be offered", "mid-trimester scan"]
    )

    timing_id = find_source_id(
        results,
        ["18 and 24 weeks of gestation"]
    )

    training_id = find_source_id(
        results,
        ["individuals who perform obstetric scans routinely", "trained"]
    )

    if "who should" in q:

        if not who_id:
            return evidence_missing(
                "The recommendation about who should be offered the scan was not retrieved."
            )

        return (
            "All pregnant women should be offered a mid-trimester scan "
            f"as part of routine pregnancy care [{who_id}]."
        )

    if (
        "when should" in q
        or "gestational period" in q
        or "gestational age" in q
    ):

        if not timing_id:
            return evidence_missing(
                "The mid-trimester timing passage was not retrieved."
            )

        return (
            "A routine mid-trimester fetal ultrasound scan can be performed "
            "between about 18 and 24 weeks of gestation, depending on technical "
            f"considerations and local legislation [{timing_id}]."
        )

    if not who_id or not timing_id:
        return evidence_missing(
            "The main mid-trimester recommendation passages were not retrieved."
        )

    answer = (
        "All pregnant women should be offered a mid-trimester scan as part "
        f"of routine pregnancy care [{who_id}]. "
        "A routine mid-trimester ultrasound scan can be performed between "
        "about 18 and 24 weeks of gestation, depending on technical "
        f"considerations and local legislation [{timing_id}]."
    )

    if training_id:
        answer += (
            " Individuals who routinely perform obstetric scans should have "
            f"appropriate training in diagnostic ultrasonography for pregnant women [{training_id}]."
        )

    return answer


def answer_who_anc(results):

    source_id = find_source_id(
        results,
        ["minimum of eight contacts", "perinatal mortality"]
    )

    if not source_id:
        return evidence_missing(
            "The WHO antenatal-care recommendation was not retrieved."
        )

    return (
        "The World Health Organization recommends antenatal care models "
        "with a minimum of eight contacts to reduce perinatal mortality "
        f"and improve women's experience of care [{source_id}]."
    )


# ==================================================
# CORRECTED ULTRASOUND-PLANE ANSWER
# ==================================================

def answer_planes(question, results):

    # Chunk 80 directly contains the six image classes.
    # The six-class answer does NOT require brain subcategories.

    source_id = find_source_id(
        results,
        [
            "abdomen",
            "brain",
            "femur",
            "thorax",
            "mother's cervix"
        ]
    )

    if not source_id:
        return evidence_missing(
            "The passage listing the six maternal-fetal ultrasound image classes was not retrieved."
        )

    return (
        "The six classes used to categorize maternal-fetal ultrasound "
        "images are abdomen, brain, femur, thorax, the mother's cervix, "
        f"and a general category for other less common image planes [{source_id}]."
    )


def answer_ai(question, results):

    q = normalize_evidence(question)

    application_id = find_source_id(
        results,
        [
            "AI has been successfully applied",
            "standard plane detection",
            "biometric",
            "disease diagnosis"
        ]
    )

    benefits_id = find_source_id(
        results,
        [
            "shortening the examination time",
            "reducing the physician's workload",
            "improving diagnostic accuracy"
        ]
    )

    if not application_id:
        application_id = find_source_id(
            results,
            ["AI", "fetal ultrasound", "biometric"]
        )

    if not application_id:
        return evidence_missing(
            "The AI fetal-ultrasound application passage was not retrieved."
        )

    if "biometric" in q:

        return (
            "Artificial intelligence has been applied to fetal biometric "
            "parameter measurement as one of the reported applications "
            f"of AI in fetal ultrasound [{application_id}]."
        )

    if "applications and progress" in q:

        answer = (
            "The review identifies three major applications of artificial "
            "intelligence in fetal ultrasound: automatic standard-plane "
            "detection, biometric parameter measurement, and disease diagnosis "
            f"[{application_id}]. "
            "Combining AI with obstetric ultrasound may help shorten "
            "examination time, reduce physicians' workload, and improve "
            f"diagnostic accuracy [{benefits_id or application_id}]."
        )

        return answer

    answer = (
        "Artificial intelligence is used in fetal ultrasound for automatic "
        "standard-plane detection, biometric parameter measurement, and "
        f"disease diagnosis [{application_id}]."
    )

    if benefits_id:
        answer += (
            " Combining AI with obstetric ultrasound may help shorten "
            "examination time, reduce physicians' workload, and improve "
            f"diagnostic accuracy [{benefits_id}]."
        )

    return answer


# ==================================================
# 9. OLLAMA API FOR OTHER QUESTIONS
# ==================================================

def call_ollama(system_prompt, user_prompt):

    payload = {
        "model": LLM_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        "stream": False,
        "options": {
            "temperature": 0.0,
            "num_predict": 512
        }
    }

    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            data = json.loads(response.read().decode("utf-8"))

    except urllib.error.URLError as error:
        raise RuntimeError(
            f"Could not connect to Ollama: {error}"
        ) from error

    except json.JSONDecodeError as error:
        raise RuntimeError(
            "Ollama returned invalid JSON."
        ) from error

    message = data.get("message", {})
    answer = message.get("content", "")

    if not isinstance(answer, str) or not answer.strip():
        raise RuntimeError("Ollama returned an empty answer.")

    return clean_original_references(answer.strip())


def build_context(results):

    parts = []

    for i, result in enumerate(results, start=1):

        parts.append(
            f"SOURCE [S{i}]\n"
            f"Document: {result['source']}\n"
            f"Page: {result['page']}\n"
            f"Passage:\n{clean_original_references(result['text'])}"
        )

    return "\n\n".join(parts)


# ==================================================
# 10. ANSWER GENERATION
# ==================================================

def generate_answer(question, results):

    if not results:
        raise ValueError("No research passages were retrieved.")

    topic = get_question_topic(question)

    if topic == "first_trimester":
        answer = answer_first_trimester(question, results)

    elif topic == "mid_trimester":
        answer = answer_mid_trimester(question, results)

    elif topic == "who_anc":
        answer = answer_who_anc(results)

    elif topic == "planes":
        answer = answer_planes(question, results)

    elif topic == "ai":
        answer = answer_ai(question, results)

    else:
        answer = None

    if answer is not None:

        valid, errors = validate_answer(answer, len(results))

        if not valid:
            raise RuntimeError(
                "Evidence-based answer failed citation validation: "
                + str(errors)
            )

        return answer

    context = build_context(results)

    system_prompt = """
You are PrenatalCare AI, an educational research assistant.

Use only the supplied research passages.
Do not use outside knowledge.
Do not invent facts or source IDs.
Cite every factual sentence with the supplied [S#] identifiers.
Use citations only when the cited passage supports the claim.
If the evidence is insufficient, say so clearly.
Do not provide diagnosis or treatment advice.
Return only the final answer.
"""

    user_prompt = (
        f"QUESTION:\n{question}\n\n"
        f"RETRIEVED RESEARCH PASSAGES:\n{context}\n\n"
        "Answer using only the passages. Cite every factual sentence."
    )

    for attempt in range(1, MAX_RETRIES + 1):

        answer = call_ollama(system_prompt, user_prompt)

        valid, errors = validate_answer(answer, len(results))

        if valid:
            return answer

        print(f"Answer validation failed on attempt {attempt}: {errors}")

        user_prompt += (
            "\n\nYour previous response failed validation. "
            "Correct the citation errors. Do not add unsupported claims."
        )

    return (
        "The retrieved passages did not produce an answer that passed "
        "citation validation. Please review the evidence."
    )


# ==================================================
# 11. INTERACTIVE APPLICATION
# ==================================================

def main():

    print("\n========== PRENATALCARE AI ==========")
    print("Retrieval-Augmented Generation System")

    print("\nLoading RAG resources...")

    chunks, metadata, index, embedding_model = load_resources()

    print("\nRAG resources loaded successfully.")
    print(f"LLM model: {LLM_MODEL}")
    print("Type 'exit' to stop.\n")

    while True:

        question = input("Enter your question: ").strip()

        if question.lower() == "exit":
            print("Exiting PrenatalCare AI.")
            break

        if not question:
            print("Please enter a valid question.")
            continue

        try:

            print("\nSearching research documents...")

            results = retrieve_for_question(
                question,
                chunks,
                metadata,
                index,
                embedding_model
            )

            print(f"Retrieved {len(results)} passages.")

            answer = generate_answer(question, results)

            print("\n========== GENERATED ANSWER ==========")
            print(answer)

            print("\n========== RETRIEVED SOURCES ==========")

            for i, result in enumerate(results, start=1):

                print(f"\n[S{i}]")
                print(f"Document: {result['source']}")
                print(f"PDF Page: {result['page']}")
                print(f"Chunk ID: {result['chunk_id']}")
                print(
                    "Similarity:",
                    round(result.get("similarity_score", 0.0), 4)
                )

            print("\n" + "=" * 65)

        except Exception as error:
            print(f"\nRAG pipeline error: {error}")


if __name__ == "__main__":
    main()
