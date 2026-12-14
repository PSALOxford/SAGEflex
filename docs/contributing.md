---
orphan: true
---

# Developer guide

1. Create an issue before working.
2. Link the PR to that issue.
3. No giant PR, a PR for an issue.
4. Coding style (can be sent to your coding agents):
    1. All functions must specify input, output, their shapes, and a brief description on purposes.
    2. Avoid functions that are too short, e.g., <= 5 lines, or crazily nested.
    3. Naming of functions, variables, classes, file names, and folder names should use common words and have physical/engineering meanings when possible.
    4. One-sentence commit messege
5. Ensure no performance degradation for all experiments relavant to your PR. The SAGEflex paper can be a good result reference.
