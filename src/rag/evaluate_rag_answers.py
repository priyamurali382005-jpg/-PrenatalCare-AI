import json
import re
from pathlib import Path

from retrieve_chunks import load_resources
from rag_pipeline import (
    generate_answer,
    retrieve_for_question
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

QUESTIONS_PATH = (
    PROJECT_ROOT / "evaluation" / "rag" / "retrieval_questions.json"
)

OUTPUT_PATH = (
    PROJECT_ROOT / "evaluation" / "rag" / "rag_answer_evaluation.json"
)


STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be",
    "been", "being", "to", "of", "in", "on", "at", "for",
    "from", "by", "with", "about", "as", "and", "or",
    "but", "if", "then", "than", "that", "this", "these",
    "those", "it", "its", "what", "which", "who", "whom",
    "when", "where", "why", "how", "does", "do", "did",
    "can", "could", "should", "would", "will", "may",
    "might", "has", "have", "had", "not", "also", "into",
    "their", "they", "them", "there", "through", "such",
    "other", "each", "both", "more", "most", "some",
    "any", "many", "much", "used", "use"
}


ABSTENTION_PHRASES = (
    "i cannot determine",
    "i don't know",
    "not provided in the retrieved",
    "insufficient information",
    "the retrieved research passages do not provide",
    "the available information does not"
)


# ==================================================
# 1. TEXT PROCESSING
# ==================================================

def tokenize(text):

    words = re.findall(r"[a-zA-Z0-9]+", text.lower())

    return {
        word for word in words
        if word not in STOPWORDS and len(word) > 1
    }


def split_sentences(answer):
    """
    Split sentences while retaining citations attached
    to the sentence they support.
    """

    normalized = re.sub(
        r"([.!?])\s+(\[(?:S\d+(?:\s*,\s*S\d+)*)\])",
        r"\1\2",
        answer
    )

    parts = re.split(
        r"(?<=[.!?])\s+",
        normalized
    )

    return [
        part.strip()
        for part in parts
        if part.strip()
    ]


# ==================================================
# 2. CITATION VALIDATION
# ==================================================

def validate_citations(answer, results):

    bracket_contents = re.findall(
        r"\[([^\]]+)\]",
        answer
    )

    citations_found = []
    invalid_citations = []
    original_references = []
    invalid_formats = []

    valid_numbers = {
        str(i) for i in range(1, len(results) + 1)
    }

    for content in bracket_contents:

        tokens = [
            token.strip()
            for token in content.split(",")
        ]

        if tokens and all(
            re.fullmatch(r"S\d+", token)
            for token in tokens
        ):

            for token in tokens:

                number = token[1:]
                citations_found.append(number)

                if number not in valid_numbers:
                    invalid_citations.append(number)

        elif re.fullmatch(r"\d+", content.strip()):

            original_references.append(content.strip())

        else:

            invalid_formats.append(f"[{content}]")

    citation_syntax_valid = (
        len(citations_found) > 0
        and len(original_references) == 0
        and len(invalid_formats) == 0
    )

    source_ids_valid = (
        len(citations_found) > 0
        and len(invalid_citations) == 0
    )

    return {
        "citations_found": citations_found,
        "citation_syntax_valid": citation_syntax_valid,
        "source_ids_valid": source_ids_valid,
        "citation_format_valid": (
            citation_syntax_valid and source_ids_valid
        ),
        "missing_citations": len(citations_found) == 0,
        "invalid_citations": invalid_citations,
        "original_paper_references": original_references,
        "invalid_formats": invalid_formats
    }


# ==================================================
# 3. CITATION-TO-EVIDENCE CHECK
# ==================================================

def evaluate_citation_evidence(answer, results):
    """
    Lexical overlap is a screening measure.
    It does not prove semantic correctness.
    """

    source_map = {
        f"S{i}": result["text"]
        for i, result in enumerate(results, start=1)
    }

    evidence_checks = []

    sentences = split_sentences(answer)

    for sentence_number, sentence in enumerate(
        sentences,
        start=1
    ):

        citation_groups = re.findall(
            r"\[([^\]]+)\]",
            sentence
        )

        citation_ids = []

        for group in citation_groups:

            for token in group.split(","):

                token = token.strip()

                if re.fullmatch(r"S\d+", token):
                    citation_ids.append(token)

        claim_text = re.sub(
            r"\[[^\]]*\]",
            "",
            sentence
        ).strip()

        claim_tokens = tokenize(claim_text)

        if not claim_tokens:
            continue

        if not citation_ids:

            evidence_checks.append({
                "sentence_number": sentence_number,
                "sentence": sentence,
                "citation_ids": [],
                "status": "UNCITED",
                "overlap_score": 0.0
            })

            continue

        valid_ids = [
            citation_id
            for citation_id in citation_ids
            if citation_id in source_map
        ]

        if not valid_ids:

            evidence_checks.append({
                "sentence_number": sentence_number,
                "sentence": sentence,
                "citation_ids": citation_ids,
                "status": "INVALID_SOURCE_ID",
                "overlap_score": 0.0
            })

            continue

        evidence_tokens = set()

        for citation_id in valid_ids:
            evidence_tokens.update(
                tokenize(source_map[citation_id])
            )

        overlap_count = len(
            claim_tokens.intersection(evidence_tokens)
        )

        overlap_score = (
            overlap_count / len(claim_tokens)
        )

        status = (
            "LEXICAL_OVERLAP_FOUND"
            if overlap_score >= 0.20
            else "LOW_OVERLAP_REVIEW_REQUIRED"
        )

        evidence_checks.append({
            "sentence_number": sentence_number,
            "sentence": sentence,
            "citation_ids": citation_ids,
            "status": status,
            "overlap_score": round(overlap_score, 3)
        })

    cited = [
        item for item in evidence_checks
        if item["status"] not in (
            "UNCITED",
            "INVALID_SOURCE_ID"
        )
    ]

    overlap_found = sum(
        item["status"] == "LEXICAL_OVERLAP_FOUND"
        for item in cited
    )

    low_overlap = sum(
        item["status"] == "LOW_OVERLAP_REVIEW_REQUIRED"
        for item in cited
    )

    uncited = sum(
        item["status"] == "UNCITED"
        for item in evidence_checks
    )

    invalid = sum(
        item["status"] == "INVALID_SOURCE_ID"
        for item in evidence_checks
    )

    return {
        "sentence_checks": evidence_checks,
        "total_sentences_checked": len(evidence_checks),
        "cited_sentences_checked": len(cited),
        "lexical_overlap_found": overlap_found,
        "low_overlap_count": low_overlap,
        "uncited_sentences": uncited,
        "invalid_source_sentences": invalid,
        "all_cited_sentences_have_lexical_overlap": (
            len(cited) > 0
            and overlap_found == len(cited)
        )
    }


# ==================================================
# 4. ANSWER RELEVANCE
# ==================================================

def evaluate_answer_relevance(question, answer):

    question_tokens = tokenize(question)
    answer_tokens = tokenize(answer)

    if not question_tokens:
        return {
            "question_keyword_coverage": None,
            "status": "NOT_EVALUATED"
        }

    matched = question_tokens.intersection(answer_tokens)

    coverage = len(matched) / len(question_tokens)

    return {
        "question_keywords": sorted(question_tokens),
        "matched_keywords": sorted(matched),
        "question_keyword_coverage": round(coverage, 3),
        "status": (
            "KEYWORD_OVERLAP_FOUND"
            if coverage >= 0.30
            else "LOW_KEYWORD_OVERLAP_REVIEW_REQUIRED"
        )
    }


# ==================================================
# 5. EVALUATION
# ==================================================

def main():

    print("\n========== RAG ANSWER EVALUATION ==========")

    with open(QUESTIONS_PATH, "r", encoding="utf-8") as file:
        questions = json.load(file)

    print(f"Total questions: {len(questions)}")

    print("\nLoading RAG resources...")

    chunks, metadata, index, embedding_model = load_resources()

    evaluation_results = []

    for question_number, item in enumerate(
        questions,
        start=1
    ):

        question = item["question"]

        print("\n" + "=" * 65)
        print(f"Question {question_number}: {question}")

        try:

            # IMPORTANT:
            # Use the same retrieval strategy as the application.
            results = retrieve_for_question(
                question,
                chunks,
                metadata,
                index,
                embedding_model
            )

            if not results:
                raise ValueError("No relevant passages retrieved.")

            answer = generate_answer(question, results)

            citation_check = validate_citations(
                answer,
                results
            )

            evidence_check = evaluate_citation_evidence(
                answer,
                results
            )

            relevance_check = evaluate_answer_relevance(
                question,
                answer
            )

            expected_retrieved = any(
                result["source"] == item["expected_source"]
                and result["page"] == item["expected_page"]
                for result in results
            )

            abstention_detected = any(
                phrase in answer.lower()
                for phrase in ABSTENTION_PHRASES
            )

            record = {
                "question_number": question_number,
                "question": question,
                "expected_source": item["expected_source"],
                "expected_page": item["expected_page"],
                "expected_page_retrieved": expected_retrieved,
                "answer": answer,
                "abstention_detected": abstention_detected,
                "citation_check": citation_check,
                "evidence_check": evidence_check,
                "relevance_check": relevance_check,
                "retrieved_sources": [
                    {
                        "citation_id": f"S{i}",
                        "source": result["source"],
                        "page": result["page"],
                        "chunk_id": result["chunk_id"],
                        "similarity_score": result.get(
                            "similarity_score",
                            0.0
                        ),
                        "hybrid_score": result.get(
                            "hybrid_score",
                            0.0
                        ),
                        "text": result["text"]
                    }
                    for i, result in enumerate(
                        results,
                        start=1
                    )
                ]
            }

            evaluation_results.append(record)

            print("\nGenerated answer:")
            print(answer)

            print(
                "\nExpected page retrieved:",
                expected_retrieved
            )

            print(
                "Citation syntax valid:",
                citation_check["citation_syntax_valid"]
            )

            print(
                "Citation source IDs valid:",
                citation_check["source_ids_valid"]
            )

            print(
                "Cited sentences with lexical overlap:",
                evidence_check["lexical_overlap_found"],
                "/",
                evidence_check["cited_sentences_checked"]
            )

            print(
                "Uncited sentences:",
                evidence_check["uncited_sentences"]
            )

            print(
                "Low-overlap sentences:",
                evidence_check["low_overlap_count"]
            )

            print(
                "Question keyword coverage:",
                relevance_check["question_keyword_coverage"]
            )

            if abstention_detected:
                print("Possible abstention detected.")

        except Exception as error:

            print(f"\nEvaluation error: {error}")

            evaluation_results.append({
                "question_number": question_number,
                "question": question,
                "error": str(error)
            })

    # Save detailed results.
    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:

        json.dump(
            evaluation_results,
            file,
            indent=4,
            ensure_ascii=False
        )

    successful = [
        item for item in evaluation_results
        if "answer" in item
    ]

    total = len(questions)

    syntax_valid = sum(
        item["citation_check"]["citation_syntax_valid"]
        for item in successful
    )

    source_valid = sum(
        item["citation_check"]["source_ids_valid"]
        for item in successful
    )

    format_valid = sum(
        item["citation_check"]["citation_format_valid"]
        for item in successful
    )

    expected_retrieved = sum(
        item["expected_page_retrieved"]
        for item in successful
    )

    overlap_sentences = sum(
        item["evidence_check"]["lexical_overlap_found"]
        for item in successful
    )

    cited_sentences = sum(
        item["evidence_check"]["cited_sentences_checked"]
        for item in successful
    )

    uncited_sentences = sum(
        item["evidence_check"]["uncited_sentences"]
        for item in successful
    )

    low_overlap = sum(
        item["evidence_check"]["low_overlap_count"]
        for item in successful
    )

    abstentions = sum(
        item["abstention_detected"]
        for item in successful
    )

    print("\n========== EVALUATION SUMMARY ==========")

    print(f"Total questions: {total}")
    print(f"Successfully evaluated: {len(successful)}")
    print(f"Failed: {total - len(successful)}")

    print(
        f"Citation syntax valid: "
        f"{syntax_valid}/{len(successful)}"
    )

    print(
        f"Citation source IDs valid: "
        f"{source_valid}/{len(successful)}"
    )

    print(
        f"Complete citation format valid: "
        f"{format_valid}/{len(successful)}"
    )

    print(
        f"Expected source and page retrieved: "
        f"{expected_retrieved}/{len(successful)}"
    )

    print(
        f"Cited sentences with lexical overlap: "
        f"{overlap_sentences}/{cited_sentences}"
    )

    print(f"Uncited sentences: {uncited_sentences}")
    print(f"Low-overlap sentences: {low_overlap}")
    print(f"Answers with possible abstentions: {abstentions}")

    print("\nIMPORTANT:")
    print("Lexical overlap is a screening measure.")
    print("It does not establish semantic or factual correctness.")

    print(f"\nResults saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()