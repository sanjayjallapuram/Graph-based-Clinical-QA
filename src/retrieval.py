
import re
from pathlib import Path

import chromadb
import networkx as nx
from chromadb.utils import embedding_functions


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DATA_DIR = Path("data/processed")

CHROMA_DIR = DATA_DIR / "chroma_db"
GRAPH_FILE = DATA_DIR / "clinical_graph.graphml"

COLLECTION_NAME = "icmr_clinical_guidelines"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


# --------------------------------------------------
# TEXT UTILITIES
# --------------------------------------------------

def tokenize(text):
    """Convert text into useful lowercase search terms."""

    stop_words = {
        "the", "and", "for", "with", "from", "that",
        "this", "what", "when", "where", "which",
        "how", "does", "are", "is", "of", "in",
        "to", "a", "an", "on", "by", "be", "as"
    }

    words = re.findall(r"[a-zA-Z0-9]+", str(text).lower())

    return {
        word for word in words
        if len(word) > 2 and word not in stop_words
    }


def format_metadata(metadata):
    """Format source information for citations."""

    filename = metadata.get("source_file", "Unknown source")
    page = metadata.get("page", "Unknown")

    return f"[Source: {filename}, Page: {page}]"


# --------------------------------------------------
# VECTOR RETRIEVAL
# --------------------------------------------------

def load_vector_collection():

    if not CHROMA_DIR.exists():
        raise FileNotFoundError(
            "ChromaDB not found. Run: python -m src.vector_store"
        )

    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR)
    )

    embedding_function = (
        embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=EMBEDDING_MODEL
        )
    )

    collection = client.get_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_function
    )

    return collection


def semantic_search(query, top_k=4):

    collection = load_vector_collection()

    results = collection.query(
        query_texts=[query],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"]
    )

    retrieved = []

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    for document, metadata, distance in zip(
        documents, metadatas, distances
    ):

        retrieved.append({
            "text": document,
            "metadata": metadata,
            "distance": distance,
            "citation": format_metadata(metadata)
        })

    return retrieved


# --------------------------------------------------
# KNOWLEDGE GRAPH RETRIEVAL
# --------------------------------------------------

def load_knowledge_graph():

    if not GRAPH_FILE.exists():
        raise FileNotFoundError(
            "Clinical graph not found. Run: python -m src.graph_builder"
        )

    return nx.read_graphml(GRAPH_FILE)


def attribute_text(attributes):

    values = []

    for key, value in attributes.items():
        if value is not None:
            values.append(str(value))

    return " ".join(values)



def graph_search(query, vector_results=None, max_nodes=8):

    graph = load_knowledge_graph()

    query_tokens = tokenize(query)

    # Identify documents returned by vector search.
    relevant_sources = set()

    if vector_results:
        relevant_sources = {
            item["metadata"].get("source_file")
            for item in vector_results
            if item.get("metadata", {}).get("source_file")
        }

    scored_nodes = []

    # Match graph nodes against the actual question.
    for node_id, attributes in graph.nodes(data=True):

        source_file = attributes.get("source_file")

        # Restrict graph search to relevant documents.
        if relevant_sources and source_file not in relevant_sources:
            continue

        name = str(attributes.get("name", ""))
        evidence = str(attributes.get("evidence_text", ""))

        searchable_text = name + " " + evidence
        node_tokens = tokenize(searchable_text)

        overlap = query_tokens.intersection(node_tokens)

        if not overlap:
            continue

        score = len(overlap)

        # Prefer complete concept-name matches.
        name_tokens = tokenize(name)

        if name_tokens and name_tokens.issubset(query_tokens):
            score += 5

        scored_nodes.append(
            (score, node_id, attributes)
        )

    # Sort by matching strength.
    scored_nodes.sort(
        key=lambda item: item[0],
        reverse=True
    )

    # Explicitly identify matching seed nodes.
    seed_nodes = scored_nodes[:max_nodes]

    # No matching concepts: return no graph evidence.
    # Do not select unrelated condition nodes.
    if not seed_nodes:
        return []

    selected_nodes = seed_nodes

    graph_context = []
    included_nodes = set()
    included_edges = set()

    # Detect diagnostic questions once.
    diagnostic_question = any(
        word in query.lower()
        for word in [
            "diagnos",
            "criteria",
            "threshold",
            "glucose",
            "hba1c",
            "fpg"
        ]
    )

    # Expand one hop to retrieve connected concepts.
    for score, node_id, attributes in selected_nodes:

        if node_id not in included_nodes:

            graph_context.append({
                "type": "node",
                "node_id": node_id,
                "attributes": dict(attributes)
            })

            included_nodes.add(node_id)

        neighbors = set(graph.successors(node_id))
        neighbors.update(graph.predecessors(node_id))

        for neighbor in neighbors:

            neighbor_attributes = graph.nodes[neighbor]

            neighbor_source = neighbor_attributes.get(
                "source_file"
            )

            if (
                relevant_sources
                and neighbor_source not in relevant_sources
            ):
                continue

            # Retrieve edge information.
            if graph.is_multigraph():
                edge_data = graph.get_edge_data(node_id, neighbor)
                edge_items = list(edge_data.items())
            else:
                edge_data = graph.get_edge_data(node_id, neighbor)

                if edge_data is None:
                    continue

                edge_items = [(None, edge_data)]

            for edge_key, edge_attributes in edge_items:

                relation = str(
                    edge_attributes.get("relation", "")
                ).lower()

                # Diagnostic questions should retrieve
                # threshold relationships only.
                if diagnostic_question:

                    if (
                        relation != "has_threshold"
                        or neighbor_attributes.get("node_type") != "threshold"
                    ):
                        continue

                edge_id = (node_id, neighbor, edge_key)

                if edge_id in included_edges:
                    continue

                # Add the connected node.
                if neighbor not in included_nodes:

                    graph_context.append({
                        "type": "node",
                        "node_id": neighbor,
                        "attributes": dict(neighbor_attributes)
                    })

                    included_nodes.add(neighbor)

                # Add the relationship.
                graph_context.append({
                    "type": "relationship",
                    "source_node": node_id,
                    "target_node": neighbor,
                    "attributes": dict(edge_attributes)
                })

                included_edges.add(edge_id)

    return graph_context



# --------------------------------------------------
# HYBRID RETRIEVAL
# --------------------------------------------------

def hybrid_retrieve(query, vector_top_k=4, graph_max_nodes=8):

    vector_results = semantic_search(
        query,
        top_k=vector_top_k
    )

    graph_results = graph_search(
        query,
        vector_results=vector_results,
        max_nodes=graph_max_nodes
    )

    return {
        "query": query,
        "vector_results": vector_results,
        "graph_results": graph_results
    }


# --------------------------------------------------
# TEST
# --------------------------------------------------

if __name__ == "__main__":

    question = input(
        "Enter a clinical question: "
    ).strip()

    if not question:
        raise ValueError("Please enter a question.")

    results = hybrid_retrieve(question)

    print("\n========== VECTOR SEARCH ==========")

    for index, item in enumerate(
        results["vector_results"], start=1
    ):

        print(f"\nResult {index}")
        print(item["citation"])
        print("Distance:", item["distance"])
        print(item["text"][:700])

    print("\n========== KNOWLEDGE GRAPH SEARCH ==========")

    for item in results["graph_results"]:

        print("\nType:", item["type"])

        for key, value in item.items():
            if key != "type":
                print(f"{key}: {value}")

    print("\n========== RETRIEVAL COMPLETE ==========")
