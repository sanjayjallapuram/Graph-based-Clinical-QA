
import json
from pathlib import Path

file_path = Path("data/processed/edges_pending_review.json")

data = json.loads(file_path.read_text(encoding="utf-8"))

pending = data["pending_review"]

print("\n========== PENDING RELATIONSHIPS ==========")

for index, edge in enumerate(pending, start=1):
    print(f"\n[{index}]")
    print("Source:", edge["source_node_id"])
    print("Relation:", edge["relation"])
    print("Target:", edge["target_node_id"])
    print("Evidence:", edge["evidence_text"])
    print("Reason:", edge["review_reason"])
    print("Document:", edge["source_file"])
    print("Page:", edge["page"])

print("\nTotal pending:", len(pending))
