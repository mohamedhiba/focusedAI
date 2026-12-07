# scripts/annotate_all.py — open every clip that is not verified yet in the annotation tool, one after another.
#   python scripts/annotate_all.py
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from focusedai.clips import list_clips  # noqa: E402

todo = [c for c in list_clips("clips", verified_only=False) if not c.verified]
here = os.path.dirname(os.path.abspath(__file__))
for i, c in enumerate(todo):
    print(f"\n[{i + 1}/{len(todo)}] {c.clip_id}  ({len(c.labels['events'])} pre-filled events"
          f"{', free clip: add every event yourself' if c.labels['meta'].get('free') else ''})")
    subprocess.run([sys.executable, os.path.join(here, "annotate.py"), c.root])
left = [c.clip_id for c in list_clips("clips", verified_only=False) if not c.verified]
print("\nAll clips verified." if not left else f"\nNot verified yet: {', '.join(left)}")
