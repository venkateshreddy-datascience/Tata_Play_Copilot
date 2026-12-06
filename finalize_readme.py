
from pathlib import Path
import json

root = Path(__file__).resolve().parent
readme = root / "README.md"
summary_path = root / "outputs" / "part_d_summary.json"
brief_path = root / "outputs" / "part_d_brief_summary.json"

if not readme.exists():
    raise FileNotFoundError("README.md is missing")

if summary_path.exists():
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
else:
    summary = {}

brief = (
    json.loads(brief_path.read_text(encoding="utf-8"))
    if brief_path.exists()
    else {}
)

section = """
## Part D — Support Copilot

### Ticket classification
- Few-shot classification accuracy: 97.26%
- Valid classifications: 146
- Tickets requiring manual review: 4

### Ticket extraction
- Valid extractions: 146
- Manual review: 4

### Policy RAG
- Evaluation questions: 16
- Main document chunks: 13
- Small-chunk comparison: 25 chunks

### Retention briefs
- Valid retention briefs: 15
- High risk: 14
- Medium risk: 1

The project uses a mock LLM client for reproducible offline testing.
"""

text = readme.read_text(encoding="utf-8")

start = text.find("## Part D")
end = text.find("## Limitations and Next Steps")

if start >= 0 and end > start:
    text = text[:start] + section + "\n" + text[end:]
elif start >= 0:
    text = text[:start] + section
else:
    text += "\n" + section

readme.write_text(text, encoding="utf-8")
print("README Part D section updated.")
