
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq
from pydantic import BaseModel, Field
import time

load_dotenv()

class Node(BaseModel):
    node_id: str
    name: str
    node_type: str
    evidence_text: str
    source_file: str
    page: int = Field(ge=1)

class Edge(BaseModel):
    source_node_id: str
    relation: str
    target_node_id: str
    evidence_text: str
    source_file: str
    page: int = Field(ge=1)


class Extraction(BaseModel):
    nodes: list[Node] = Field(default_factory=list)
    edges: list[Edge] = Field(default_factory=list)


def extract_page(client, page):
    prompt = f"""
You are extracting information from an official ICMR
Standard Treatment Workflow.

Extract clinical entities and relationships from the
provided source text.

Allowed node types:
condition, symptom, risk_factor, investigation,
threshold, treatment, lifestyle, monitoring,
referral, population, other.

Rules:
1. Use only information explicitly supported by the text.
2. Do not invent clinical facts or relationships.
3. Preserve numerical thresholds and units exactly.
4. Every node and edge must include a short exact
   supporting evidence excerpt.
5. Every edge must connect two node IDs in the nodes list.
6. Use clear directed relation names such as:
   has_symptom, has_risk_factor, requires_investigation,
   has_threshold, managed_by, monitored_by, referred_to.
7. If a relationship is unclear, omit it.
8. Do not infer treatment dosage or clinical advice.

Return valid JSON with this structure:
{{
  "nodes": [
    {{
      "node_id": "unique_id",
      "name": "entity name",
      "node_type": "condition",
      "evidence_text": "source excerpt",
      "source_file": "{page['source_file']}",
      "page": {page['page']}
    }}
  ],
  "edges": [
    {{
      "source_node_id": "existing node ID",
      "relation": "has_symptom",
      "target_node_id": "existing node ID",
      "evidence_text": "source excerpt",
      "source_file": "{page['source_file']}",
      "page": {page['page']}
    }}
  ]
}}

SOURCE TEXT:
{page['text']}
"""
    
    response = None

    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                model=os.getenv(
                    "GROQ_MODEL",
                    "llama-3.3-70b-versatile"
                ),
                temperature=0,
                response_format={"type": "json_object"},
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Return only valid JSON. "
                            "Always include nodes and edges arrays. "
                            "Never invent clinical information."
                        )
                    },
                    {"role": "user", "content": prompt}
                ]
            )
            break

        except Exception as exc:
            print(f"Groq attempt {attempt + 1} failed: {exc}")

            if attempt == 2:
                raise

            time.sleep(2)

    data = json.loads(response.choices[0].message.content)
    return Extraction.model_validate(data)


    # response = client.chat.completions.create(
    #     model=os.getenv(
    #         "GROQ_MODEL",
    #         "llama-3.3-70b-versatile"
    #     ),
    #     temperature=0,
    #     response_format={"type": "json_object"},
    #     messages=[
    #         {
    #             "role": "system",
    #             "content": (
    #                 "You are a JSON-only clinical information extraction system. "
    #                 "Return exactly one valid JSON object. "
    #                 "Do not use Markdown, code fences, or explanatory text. "
    #                 "The object must contain both nodes and edges arrays. "
    #                 "If no relationships are found, return an empty edges array. "
    #                 "Never invent clinical information."
    #             )
    #         },
    #         {"role": "user", "content": prompt}
    #     ]
    # )

    # data = json.loads(response.choices[0].message.content)
    # return Extraction.model_validate(data)


def extract_edges(client, page, nodes):
    if len(nodes) < 2:
        return []

    node_data = [
        {
            "node_id": node.node_id,
            "name": node.name,
            "node_type": node.node_type
        }
        for node in nodes
    ]


    prompt = f"""
You are extracting relationships from an official ICMR
clinical workflow.

SOURCE TEXT:
{page['text']}

AVAILABLE NODES:
{json.dumps(node_data, ensure_ascii=False)}

Extract relationships explicitly supported by the source.

Allowed relation types:
has_symptom
has_risk_factor
requires_investigation
has_threshold
managed_by
treated_with
monitored_by
referred_to
indicated_for
contraindicated_for
associated_with
classified_as

STRICT EVIDENCE RULES:

1. Use only the supplied node IDs.
2. Every relationship must be supported by SOURCE TEXT.
3. evidence_text MUST be copied verbatim from SOURCE TEXT.
4. Never paraphrase or summarize evidence.
5. Never use ellipses (...) or omitted text.
6. Prefer a short, continuous source excerpt.
7. For multiple relationships, provide evidence for
   each individual relationship.
8. Do not use the same broad excerpt for unrelated
   relationships unless it independently supports each.
9. If evidence is unclear, omit the relationship.
10. Do not infer treatment dosage or clinical advice.

Return JSON:
{{
  "edges": [
    {{
      "source_node_id": "existing_node_id",
      "relation": "has_symptom",
      "target_node_id": "existing_node_id",
      "evidence_text": "exact continuous source excerpt",
      "source_file": "{page['source_file']}",
      "page": {page['page']}
    }}
  ]
}}
"""

    response = client.chat.completions.create(
        model=os.getenv(
            "GROQ_MODEL",
            "llama-3.3-70b-versatile"
        ),
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": (
                    "Extract only explicitly supported "
                    "clinical relationships. Never invent facts."
                )
            },
            {"role": "user", "content": prompt}
        ]
    )

    data = json.loads(response.choices[0].message.content)

    raw_edges = data.get("edges", [])
    valid_ids = {node.node_id for node in nodes}

    validated_edges = []

    for item in raw_edges:
        try:
            edge = Edge.model_validate(item)

            if (
                edge.source_node_id in valid_ids
                and edge.target_node_id in valid_ids
                and edge.source_node_id != edge.target_node_id
                and edge.evidence_text.strip()
            ):
                validated_edges.append(edge)

        except Exception as exc:
            print("Invalid relationship skipped:", exc)

    return validated_edges


def main():
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise RuntimeError("GROQ_API_KEY is missing from .env")

    input_path = Path("data/processed/pages.json")

    if not input_path.exists():
        raise FileNotFoundError(
            "Run python -m src.ingest first."
        )

    pages = json.loads(
        input_path.read_text(encoding="utf-8")
    )

    client = Groq(api_key=api_key)

    # Fresh collections on every execution
    all_nodes = []
    all_edges = []

    for page in pages:
        if not page["text"].strip():
            continue

        print("\nExtracting:", page["source_file"])

        result = extract_page(client, page)

        # Namespace IDs to prevent collisions between
        # different documents and pages.
        prefix = (
            Path(page["source_file"]).stem
            + "_p"
            + str(page["page"])
        )

        for node in result.nodes:
            node.node_id = f"{prefix}_{node.node_id}"

        print("Extracted nodes:", len(result.nodes))

        edges = extract_edges(
            client,
            page,
            result.nodes
        )

        print("Extracted relationships:", len(edges))

        all_nodes.extend(
            node.model_dump() for node in result.nodes
        )

        all_edges.extend(
            edge.model_dump() for edge in edges
        )

    # Check global node IDs
    node_ids = {node["node_id"] for node in all_nodes}

    if len(node_ids) != len(all_nodes):
        raise ValueError("Duplicate node IDs detected.")

    # Check that every relationship has valid endpoints
    valid_edges = []

    for edge in all_edges:
        if (
            edge["source_node_id"] in node_ids
            and edge["target_node_id"] in node_ids
        ):
            valid_edges.append(edge)

    output_dir = Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)

    output = {
        "nodes": all_nodes,
        "edges": valid_edges
    }

    output_file = output_dir / "candidate_knowledge.json"

    output_file.write_text(
        json.dumps(
            output,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("\n========== EXTRACTION SUMMARY ==========")
    print("Total nodes:", len(all_nodes))
    print("Total edges:", len(valid_edges))
    print("Unique node IDs:", len(node_ids))
    print("Saved:", output_file)


if __name__ == "__main__":
    main()
