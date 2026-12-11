
import os
import json
import re

from dotenv import load_dotenv
from groq import Groq

from src.retrieval import hybrid_retrieve


# --------------------------------------------------
# Configuration
# --------------------------------------------------

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv(
    "GROQ_MODEL",
    "llama-3.3-70b-versatile"
)

# Assumes ChromaDB uses cosine distance.
MAX_DISTANCE = float(
    os.getenv("MAX_DISTANCE", "0.55")
)

client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None


# --------------------------------------------------
# Common response
# --------------------------------------------------

def abstain(message):
    return {
        "answer": message,
        "supported": False,
        "sources": []
    }


# --------------------------------------------------
# Context formatting
# --------------------------------------------------

def format_vector_context(vector_results):

    relevant_results = []

    for result in vector_results:

        distance = result.get("distance")

        if distance is None:
            continue

        try:
            distance = float(distance)
        except (TypeError, ValueError):
            continue

        if distance <= MAX_DISTANCE:
            relevant_results.append(result)

    context_parts = []
    evidence_map = {}

    for index, result in enumerate(
        relevant_results,
        start=1
    ):

        evidence_id = f"E{index}"

        citation = result.get(
            "citation",
            "Source unavailable"
        )

        text = result.get("text", "")

        evidence_map[evidence_id] = {
            "citation": citation,
            "text": text
        }

        context_parts.append(
            f"""
[{evidence_id}]
Citation: {citation}

Evidence:
{text}
"""
        )

    return (
        relevant_results,
        "\n".join(context_parts),
        evidence_map
    )


def format_graph_context(graph_results):

    if not graph_results:
        return ""

    context_parts = []

    for index, item in enumerate(
        graph_results,
        start=1
    ):

        if isinstance(item, dict):

            formatted_item = json.dumps(
                item,
                indent=2,
                ensure_ascii=False,
                default=str
            )

        else:
            formatted_item = str(item)

        context_parts.append(
            f"[G{index}]\n{formatted_item}"
        )

    return "\n\n".join(context_parts)


# --------------------------------------------------
# Evidence validation
# --------------------------------------------------

def validate_retrieval(retrieval):

    vector_results = retrieval.get(
        "vector_results",
        []
    )

    graph_results = retrieval.get(
        "graph_results",
        []
    )

    relevant_vectors, vector_context, evidence_map = (
        format_vector_context(vector_results)
    )

    graph_context = format_graph_context(graph_results)

    if not relevant_vectors:

        return {
            "supported": False,
            "reason": "No sufficiently relevant ICMR evidence found.",
            "vector_context": "",
            "graph_context": "",
            "evidence_map": {}
        }

    return {
        "supported": True,
        "reason": None,
        "vector_context": vector_context,
        "graph_context": graph_context,
        "evidence_map": evidence_map
    }


# --------------------------------------------------
# LLM answer generation
# --------------------------------------------------

def generate_answer(
    question,
    vector_context,
    graph_context
):

    if client is None:
        raise RuntimeError(
            "GROQ_API_KEY is missing. "
            "Configure it in your .env file."
        )

    system_prompt = """
You are an evidence-grounded clinical guideline
question-answering assistant using official ICMR documents.

STRICT RULES:

1. Answer only using the supplied ICMR vector evidence.
2. Never use general medical knowledge to fill gaps.
3. Do not invent diagnoses, thresholds, medicines,
   dosages, treatment steps, or recommendations.
4. Every clinical statement must be supported by
   a supplied vector evidence passage.
5. Cite every factual claim using exactly:
   [E1], [E2], etc.

6. Use only evidence IDs supplied in vector evidence.
7. Never invent citation IDs.
8. Never cite graph IDs such as [G1] or [G15].
9. Include citations in every factual paragraph or bullet.
10. Preserve numerical values, units, conditions,
    AND/OR logic, and population applicability exactly.
11. Knowledge graph relationships are candidate contextual
    information, not independently verified clinical facts.
12. Do not use graph relationships alone as proof
    of a clinical recommendation.
13. If evidence is insufficient or ambiguous,
    explicitly state that the documents do not provide
    enough information.
14. For classification questions, provide only the
    requested classification categories and thresholds.
15. Do not claim that treatment is urgent, indicated,
    recommended, or contraindicated unless the source
    explicitly states this.
16. Do not infer that a test needs or does not need
    repeating unless the source explicitly states it.
17. Do not add diagnostic confirmation criteria,
    treatment recommendations, monitoring advice,
    or unrelated clinical information unless explicitly
    requested by the user.
18. For classification questions, provide classification
    only. Do not add treatment advice unless requested
    and directly supported by the evidence.
19. For comparisons, describe only the criteria and
    conditions explicitly stated in the retrieved passages.
20. Do not infer single-test sufficiency, repeat-testing
    requirements, confirmation protocols, or diagnostic
    procedures from numerical thresholds alone.
21. Do not introduce medical equipment, measurement
    methods, symptoms, or clinical classifications
    unless explicitly stated in the evidence.
22. When a comparison cannot establish a particular
    detail from the supplied evidence, state:
    "Not established by the retrieved ICMR evidence."
23. Do not claim that all statements are directly
    supported unless each claim is supported by
    its cited passage.
24. If evidence does not support every condition in
    a requested comparison, explicitly abstain.

This is an educational decision-support prototype,
not a substitute for a qualified treating physician.
"""

    user_prompt = f"""
Question:
{question}

ICMR DOCUMENT EVIDENCE:

Vector-retrieved passages:
{vector_context}

Knowledge graph relationships:
{graph_context}

Answer using only the supplied vector evidence.

Use evidence IDs exactly as provided.
Do not cite graph IDs.

If the evidence does not answer the question,
explicitly abstain.
"""

    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],
        temperature=0.1,
        max_tokens=1200
    )

    return response.choices[0].message.content.strip()


# --------------------------------------------------
# Citation validation
# --------------------------------------------------

def normalize_answer(answer):

    return re.sub(
        r"[\u200b-\u200f\u2060\ufeff]",
        "",
        answer
    )


def validate_citations(answer, evidence_map):

    answer = normalize_answer(answer)

    # Graph IDs are never valid citations.
    if re.search(
        r"[\[【]\s*G\d+\s*[\]】]",
        answer,
        re.IGNORECASE
    ):
        return False, []

    citation_pattern = re.compile(
        r"[\[【]\s*\**\s*E(\d+)\s*\**\s*[\]】]",
        re.IGNORECASE
    )

    cited_ids = citation_pattern.findall(answer)

    available_ids = {
        evidence_id[1:]
        for evidence_id in evidence_map
    }

    if not cited_ids:
        return False, []

    for citation_id in cited_ids:

        if citation_id not in available_ids:
            return False, []

    used_ids = list(
        dict.fromkeys(
            f"E{citation_id}"
            for citation_id in cited_ids
        )
    )

    return True, used_ids


# --------------------------------------------------
# Comparison coverage validation
# --------------------------------------------------

def validate_comparison_coverage(
    question,
    evidence_map,
    used_evidence_ids
):

    q = question.lower()

    is_comparison = any(
        word in q
        for word in [
            "compare",
            "comparison",
            "versus",
            "vs"
        ]
    )

    asks_diabetes = "diabetes" in q
    asks_hypertension = "hypertension" in q

    if not (
        is_comparison
        and asks_diabetes
        and asks_hypertension
    ):
        return True

    cited_sources = [
        evidence_map[evidence_id]["citation"].lower()
        for evidence_id in used_evidence_ids
    ]

    has_diabetes_source = any(
        "diabetes" in source
        for source in cited_sources
    )

    has_hypertension_source = any(
        "hypertension" in source
        for source in cited_sources
    )

    return (
        has_diabetes_source
        and has_hypertension_source
    )


# --------------------------------------------------
# Generated answer validation
# --------------------------------------------------


def validate_generated_answer(question, answer):

    q = question.lower()
    a = normalize_answer(answer).lower()

    classification_terms = [
        "classif",
        "categories",
        "category",
        "blood pressure levels"
    ]

    treatment_terms = [
        "pharmacologic management",
        "pharmacological management",
        "medication indicated",
        "treatment indicated",
        "drug therapy",
        "lifestyle advice",
        "lifestyle modification recommended",
        "medicine recommended",
        "treatment recommended",
        "antihypertensive therapy recommended"
    ]

    is_classification_question = any(
        term in q for term in classification_terms
    )

    contains_treatment_claim = any(
        term in a for term in treatment_terms
    )

    if (
        is_classification_question
        and contains_treatment_claim
    ):
        return False

    return True


def filter_classification_answer(question, answer):
    """
    For classification-only questions:
    - Remove the Comment column from Markdown tables.
    - Remove standalone treatment-related statements.
    - Preserve classification thresholds and citations.
    """

    q = question.lower()

    classification_terms = [
        "classif",
        "categories",
        "category",
        "blood pressure levels"
    ]

    is_classification_question = any(
        term in q for term in classification_terms
    )

    if not is_classification_question:
        return answer

    lines = answer.splitlines()
    filtered_lines = []

    treatment_terms = [
        "pharmacologic management",
        "pharmacological management",
        "lifestyle modification",
        "lifestyle advice",
        "treatment recommended",
        "medicine recommended",
        "drug therapy",
        "medication indicated"
    ]

    for line in lines:

        stripped = line.strip()

        # Remove the Comment column from Markdown tables.
        if stripped.startswith("|") and stripped.endswith("|"):

            cells = [
                cell.strip()
                for cell in stripped.strip("|").split("|")
            ]

            if any(
                cell.lower() == "comment"
                for cell in cells
            ):
                continue

            # Remove the final column if it is a comment column.
            # This is handled using the table header below.

        # Remove standalone treatment-related statements.
        if any(
            term in stripped.lower()
            for term in treatment_terms
        ):
            continue

        filtered_lines.append(line)

    # Identify and remove the Comment column from each table row.
    result = []
    remove_column_index = None

    for line in filtered_lines:

        stripped = line.strip()

        if stripped.startswith("|") and stripped.endswith("|"):

            cells = [
                cell.strip()
                for cell in stripped.strip("|").split("|")
            ]

            if remove_column_index is None:

                comment_indices = [
                    i for i, cell in enumerate(cells)
                    if cell.lower() == "comment"
                ]

                if comment_indices:
                    remove_column_index = comment_indices[0]
                    continue

            elif remove_column_index < len(cells):

                cells.pop(remove_column_index)

                line = "| " + " | ".join(cells) + " |"

        result.append(line)

    return "\n".join(result).strip()



# --------------------------------------------------
# Abstention detection
# --------------------------------------------------

def is_abstention_answer(answer):

    patterns = [
        "do not provide enough information",
        "does not provide enough information",
        "insufficient evidence",
        "not enough information",
        "cannot determine from the provided",
        "cannot be determined from the provided",
        "unable to establish from the provided",
        "not established by the retrieved icmr evidence"
    ]

    answer_lower = normalize_answer(answer).lower()

    return any(
        pattern in answer_lower
        for pattern in patterns
    )


# --------------------------------------------------
# Treatment safety guard
# --------------------------------------------------

def requires_grade_treatment_review(question):

    has_grade = re.search(
        r"\bgrade\s*[123]\b",
        question,
        re.IGNORECASE
    )

    treatment_terms = [
        "treatment",
        "treat",
        "management",
        "medicine",
        "medication",
        "drug",
        "dosage",
        "dose",
        "therapy",
        "regimen",
        "pharmacological",
        "pharmacologic"
    ]

    asks_about_treatment = any(
        term in question.lower()
        for term in treatment_terms
    )

    return bool(
        has_grade and asks_about_treatment
    )


# --------------------------------------------------
# Main QA function
# --------------------------------------------------

def answer_question(question):

    question = question.strip()

    if not question:
        return abstain("Please enter a question.")

    # Step 1: Block unvalidated grade-specific
    # treatment questions.

    if requires_grade_treatment_review(question):

        return abstain(
            "I cannot provide a grade-specific treatment "
            "recommendation because the relationship between "
            "the hypertension grade and the retrieved treatment "
            "steps has not yet been explicitly validated against "
            "the original ICMR workflow. Manual source verification "
            "is required."
        )

    try:

        # Step 2: Hybrid retrieval.

        retrieval = hybrid_retrieve(question)

        # Step 3: Validate retrieved evidence.

        validation = validate_retrieval(retrieval)

        if not validation["supported"]:

            return abstain(
                "I could not find sufficiently relevant evidence "
                "for this question in the available ICMR documents. "
                "I cannot provide an answer based on unsupported "
                "medical information."
            )

        evidence_map = validation["evidence_map"]

        # Step 4: Generate answer.

        answer = generate_answer(
            question=question,
            vector_context=validation["vector_context"],
            graph_context=validation["graph_context"]
        )

        answer = filter_classification_answer(
            question,
            answer
        )

        if is_abstention_answer(answer):
            return abstain(answer)

        if not validate_generated_answer(question, answer):
            return abstain(
                "The generated response contained unsupported "
                "clinical claims. The answer has been withheld."
            )


        # Step 5: Detect explicit abstention.

        if is_abstention_answer(answer):
            return abstain(answer)

        # Step 6: Validate answer safety.

        if not validate_generated_answer(question, answer):

            return abstain(
                "The generated response contained claims that "
                "could not be safely validated against the "
                "retrieved evidence. The answer has been withheld."
            )

        # Step 7: Validate citation IDs.

        citations_valid, used_evidence_ids = (
            validate_citations(answer, evidence_map)
        )

        if not citations_valid:

            return abstain(
                "The generated response did not contain valid "
                "citations to the retrieved ICMR evidence. "
                "The answer has been withheld."
            )

        # Step 8: Validate comparison source coverage.

        if not validate_comparison_coverage(
            question,
            evidence_map,
            used_evidence_ids
        ):

            return abstain(
                "The retrieved citations do not cover all the "
                "conditions required for this comparison. "
                "The answer has been withheld."
            )

        # Step 9: Return only cited sources.

        sources = []

        for evidence_id in used_evidence_ids:

            citation = evidence_map[evidence_id]["citation"]

            if citation and citation not in sources:
                sources.append(citation)

        return {
            "answer": answer,
            "supported": True,
            "sources": sources
        }

    except Exception as error:

        # Keep detailed errors in the server logs,
        # not in the user-facing clinical response.
        print(f"QA pipeline error: {error}")

        return abstain(
            "An error occurred while processing the question. "
            "Please try again."
        )


# --------------------------------------------------
# Command-line testing
# --------------------------------------------------

if __name__ == "__main__":

    print("\nICMR Clinical Q&A")
    print("Type 'exit' to quit.\n")

    while True:

        question = input("Question: ").strip()

        if question.lower() in ["exit", "quit"]:
            break

        result = answer_question(question)

        print("\nAnswer:")
        print(result["answer"])

        print("\nSources:")

        if result["sources"]:

            for source in result["sources"]:
                print("-", source)

        else:
            print("No supporting source found.")

        print("\nSupported:", result["supported"])
        print("\n" + "-" * 60)
