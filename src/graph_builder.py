
import json
import re
import unicodedata
from pathlib import Path

import pymupdf as fitz
import networkx as nx


DATA_DIR = Path("data/processed")
RAW_DIR = Path("data/raw")

NODES_FILE = DATA_DIR / "candidate_knowledge.json"
PAGES_FILE = DATA_DIR / "pages.json"

GRAPH_FILE = DATA_DIR / "clinical_graph.graphml"
REVIEW_FILE = DATA_DIR / "edges_pending_review.json"


def normalize_text(text):
    text = unicodedata.normalize("NFKC", text or "")
    text = text.casefold()

    text = "".join(
        char for char in text
        if unicodedata.category(char) != "Cf"
    )

    replacements = {
        "\u2265": ">=",
        "\u2264": "<=",
        "\u2212": "-",
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u00a0": " ",
        "\u202f": " ",
        "\u00ad": "",
        "\u2022": " ",
        "\u2044": "/",
        "\uFB01": "fi",
        "\uFB02": "fl",
    }

    for old, new in replacements.items():
        text = text.replace(old, new)

    return re.sub(r"[^a-z0-9><=.%]+", "", text)


def load_data():
    if not NODES_FILE.exists():
        raise FileNotFoundError(
            "candidate_knowledge.json not found. "
            "Run python -m src.extract_knowledge first."
        )

    if not PAGES_FILE.exists():
        raise FileNotFoundError("pages.json not found.")

    knowledge = json.loads(
        NODES_FILE.read_text(encoding="utf-8")
    )

    pages = json.loads(
        PAGES_FILE.read_text(encoding="utf-8")
    )

    return knowledge, pages


def get_pdf_page_data(source_file, page_number):
    """Extract PDF blocks and word coordinates."""

    pdf_path = RAW_DIR / source_file

    if not pdf_path.exists():
        return None

    try:
        with fitz.open(pdf_path) as doc:
            page_index = int(page_number) - 1

            if not 0 <= page_index < len(doc):
                return None

            page = doc[page_index]

            blocks = []

            for block in page.get_text("blocks"):
                x0, y0, x1, y1, text = block[:5]

                if not text.strip():
                    continue

                blocks.append({
                    "text": text.strip(),
                    "normalized_text": normalize_text(text),
                    "bbox": [
                        round(x0, 2),
                        round(y0, 2),
                        round(x1, 2),
                        round(y1, 2),
                    ],
                    "block_number": (
                        block[5] if len(block) > 5 else None
                    ),
                })

            words = page.get_text("words")

            return {
                "blocks": blocks,
                "words": words,
            }

    except Exception as exc:
        print(f"PDF extraction error ({source_file}): {exc}")
        return None


def get_region_text(words, bbox):
    """Return normalized text from words inside a bounding box."""

    x0, y0, x1, y1 = bbox

    selected = [
        word[4]
        for word in words
        if (
            word[0] >= x0
            and word[1] >= y0
            and word[2] <= x1
            and word[3] <= y1
        )
    ]

    return normalize_text(" ".join(selected))


def validate_visual_region(edge, page_data):
    """
    Validate known diabetes diagnostic branches and
    hypertension classification rows using PDF coordinates.

    These are source-region matches, not clinical verification.
    """

    source_file = edge["source_file"]
    evidence = normalize_text(edge.get("evidence_text", ""))

    words = page_data["words"]

    # Diabetes diagnostic workflow.
    if source_file == "1726567245_diabetes_mellitus_type_2.pdf":

        # FPG branch.
        if "fpg" in evidence and "126" in evidence:
            bbox = (380, 270, 850, 390)

            region = get_region_text(words, bbox)

            required = [
                "fpg",
                "126",
                "mgdl",
            ]

            if all(term in region for term in required):
                return {
                    "matched": True,
                    "method": "diabetes_visual_region_component_match",
                    "bbox": bbox,
                    "review_note": (
                        "Diagnostic-region components matched. "
                        "Confirm branch association against original PDF."
                    ),
                }

        # Two-hour plasma glucose branch.
        elif (
            ("2hour" in evidence or "2h" in evidence)
            and "plasma" in evidence
            and "200" in evidence
        ):
            bbox = (380, 270, 850, 390)

            region = get_region_text(words, bbox)

            required = [
                "2h",
                "plasma",
                "glucose",
                "200",
                "mgdl",
            ]

            if all(term in region for term in required):
                return {
                    "matched": True,
                    "method": "diabetes_visual_region_component_match",
                    "bbox": bbox,
                    "review_note": (
                        "Diagnostic-region components matched. "
                        "Confirm branch association against original PDF."
                    ),
                }

    # Hypertension classification table.
    if source_file == "1778941063_hypertensioninadults_final.pdf":

        # Separate coordinate regions for each classification.
        rows = {
            "normal": {
                "bbox": (490, 195, 735, 235),
                "required": [
                    "normal", "systolic", "120",
                    "diastolic", "80",
                ],
            },
            "elevated": {
                "bbox": (480, 240, 735, 280),
                "required": [
                    "elevated", "bp", "systolic",
                    "120139", "diastolic", "8089",
                    "andor",
                ],
            },
            "grade1": {
                "bbox": (480, 270, 735, 310),
                "required": [
                    "grade1", "systolic", "140159",
                    "diastolic", "9099", "andor",
                ],
            },
            "grade2": {
                "bbox": (480, 300, 735, 340),
                "required": [
                    "grade2", "systolic", "160179",
                    "diastolic", "100109", "andor",
                ],
            },
            "grade3": {
                "bbox": (480, 330, 735, 375),
                "required": [
                    "grade3", "systolic", "180",
                    "diastolic", "110", "andor",
                ],
            },
        }

        row_key = None

        if "normal" in evidence:
            row_key = "normal"
        elif "elevated" in evidence:
            row_key = "elevated"
        elif "grade1" in evidence:
            row_key = "grade1"
        elif "grade2" in evidence:
            row_key = "grade2"
        elif "grade3" in evidence:
            row_key = "grade3"

        if row_key:
            row = rows[row_key]
            region = get_region_text(words, row["bbox"])

            if all(
                term in region
                for term in row["required"]
            ):
                return {
                    "matched": True,
                    "method": "hypertension_table_row_component_match",
                    "bbox": row["bbox"],
                    "review_note": (
                        "Classification row components matched "
                        "within the configured visual region. "
                        "Clinical interpretation still requires review."
                    ),
                }

    return {
        "matched": False,
        "reason": (
            "No supported visual-region rule matched this evidence."
        ),
    }


def validate_evidence(edge, page_data):
    evidence = normalize_text(
        edge.get("evidence_text", "")
    )

    if not evidence:
        return {
            "matched": False,
            "reason": "Empty evidence excerpt",
        }

    if page_data is None:
        return {
            "matched": False,
            "reason": "Original PDF page could not be inspected",
        }

    # First: conservative exact block matching.
    for block in page_data["blocks"]:
        if evidence in block["normalized_text"]:
            return {
                "matched": True,
                "method": "exact_normalized_block_match",
                "matched_block": block,
            }

    # Second: source-specific visual-region matching.
    visual_result = validate_visual_region(edge, page_data)

    if visual_result["matched"]:
        return visual_result

    return {
        "matched": False,
        "reason": (
            "Evidence not matched by exact block or supported "
            "visual-region validation."
        ),
    }


def build_graph(knowledge, pages):
    graph = nx.DiGraph()

    page_lookup = {
        (page["source_file"], str(page["page"]))
        for page in pages
    }

    page_cache = {}

    for node in knowledge["nodes"]:
        graph.add_node(
            node["node_id"],
            name=node["name"],
            node_type=node["node_type"],
            evidence_text=node.get("evidence_text", ""),
            source_file=node["source_file"],
            page=str(node["page"]),
        )

    accepted_edges = []
    pending_edges = []

    for edge in knowledge["edges"]:

        source_id = edge["source_node_id"]
        target_id = edge["target_node_id"]

        if source_id not in graph:
            pending_edges.append({
                **edge,
                "review_reason": "Source node does not exist",
            })
            continue

        if target_id not in graph:
            pending_edges.append({
                **edge,
                "review_reason": "Target node does not exist",
            })
            continue

        if source_id == target_id:
            pending_edges.append({
                **edge,
                "review_reason": "Self relationship",
            })
            continue

        source_file = edge["source_file"]
        page_number = str(edge["page"])
        page_key = (source_file, page_number)

        if page_key not in page_lookup:
            pending_edges.append({
                **edge,
                "review_reason": (
                    "Original source page not found in pages.json"
                ),
            })
            continue

        if page_key not in page_cache:
            page_cache[page_key] = get_pdf_page_data(
                source_file,
                page_number,
            )

        page_data = page_cache[page_key]

        result = validate_evidence(edge, page_data)

        if not result["matched"]:
            pending_edges.append({
                **edge,
                "review_reason": result["reason"],
            })
            continue

        method = result["method"]

        if method == "exact_normalized_block_match":
            block = result["matched_block"]

            bbox = block["bbox"]
            block_number = block["block_number"]

            status = "evidence_matched_pending_clinical_review"

        else:
            bbox = result["bbox"]
            block_number = "visual_region"

            status = "visual_region_match_pending_clinical_review"

        graph.add_edge(
            source_id,
            target_id,
            relation=edge["relation"],
            evidence_text=edge["evidence_text"],
            source_file=source_file,
            page=page_number,
            validation_method=method,
            validation_status=status,
            source_block=str(block_number),
            source_bbox=json.dumps(bbox),
        )

        accepted_edges.append({
            **edge,
            "validation_method": method,
            "validation_status": status,
            "source_block": block_number,
            "source_bbox": bbox,
            "review_note": result.get("review_note", ""),
        })

    return graph, accepted_edges, pending_edges


def save_graph(graph, accepted_edges, pending_edges):
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    nx.write_graphml(graph, GRAPH_FILE)

    REVIEW_FILE.write_text(
        json.dumps(
            {
                "accepted_for_review": accepted_edges,
                "pending_review": pending_edges,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def main():
    knowledge, pages = load_data()

    graph, accepted, pending = build_graph(
        knowledge,
        pages,
    )

    save_graph(graph, accepted, pending)

    print("\n========== KNOWLEDGE GRAPH SUMMARY ==========")
    print("Total nodes:", graph.number_of_nodes())
    print("Evidence-matched edges:", graph.number_of_edges())
    print("Pending review:", len(pending))
    print("Is directed:", graph.is_directed())
    print("Is DAG:", nx.is_directed_acyclic_graph(graph))

    print("\nValidation methods:")

    methods = {}

    for _, _, attributes in graph.edges(data=True):
        method = attributes["validation_method"]
        methods[method] = methods.get(method, 0) + 1

    for method, count in sorted(methods.items()):
        print(f"{method}: {count}")

    print("\nPending review reasons:")

    reasons = {}

    for edge in pending:
        reason = edge["review_reason"]
        reasons[reason] = reasons.get(reason, 0) + 1

    for reason, count in sorted(reasons.items()):
        print(f"{reason}: {count}")

    print("\nSaved graph:", GRAPH_FILE)
    print("Saved review report:", REVIEW_FILE)


if __name__ == "__main__":
    main()
