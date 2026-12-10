"""Check the README against the cup rules: at most 1,000 words and at most 2 figures or tables.

Words are counted the way a reader sees them: Markdown syntax, link targets and code fences removed.
Usage: python scripts/readme_check.py README.md
"""
import re
import sys

text = open(sys.argv[1] if len(sys.argv) > 1 else "README.md", encoding="utf-8").read()
# A captioned figure ("**Figure 1:** ..." followed by its image) counts once, not twice.
labels = len(set(re.findall(r"\*\*((?:Figure|Table) \d+)", text)))
figures = max(labels, len(re.findall(r"!\[", text)))
tables = len(re.findall(r"^\|.*\|\s*\n\|[-: |]+\|", text, flags=re.M))
plain = re.sub(r"```.*?```", " ", text, flags=re.S)
plain = re.sub(r"\]\([^)]*\)", "]", plain)
plain = re.sub(r"[#*_>`|\[\]]", " ", plain)
words = len(re.findall(r"[A-Za-z0-9][A-Za-z0-9'’.,%–\-/+·]*", plain))
print(f"words {words} / 1000, figures and tables {figures + tables} / 2")
sys.exit(0 if words <= 1000 and figures + tables <= 2 else 1)
