---
name: meshforge-verify
description: Black-box verification gate for 3d-meshforge (no draw_geometries check, compileall, pytest). Run after each milestone before committing.
---

# meshforge-verify

Always run the verification script instead of raw `pytest`:

```bash
python .agents/skills/meshforge-verify/scripts/verify.py
```

## Protocol
- **Exit 0 (`ALL CHECKS PASSED`):** Commit the current milestone changes to git and proceed to the next milestone.
- **Exit 1 (`[FAIL]`):** Read only the short failure tail (last 15 lines printed by the script). Fix the root cause concisely.
- **2-Strike Rewind Rule:** If a fix fails verification twice in a row, stop immediately, explain the root cause in 2 sentences, and ask the user to run `/rewind`.
