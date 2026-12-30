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

## Pull request titles

Use `[Type] scope: description`. For hardware-specific changes, you can
add a tag after the type. Use one space between fields and after the colon.

```text
[Doc] contributing: Document the pull request title format
[Fix] networks: Handle single-phase loads
[Perf] [AMD] networks: Reduce power flow solve time
```

- **Type** must be one of `Feat`, `Fix`, `Refactor`, `Perf`, `Doc`, `Test`, `CI`, `Chore` or `Misc`.
- **Scope** names the affected area. Use letters and digits, with `.`, `_`, `/` or `-` between words.
- **Description** briefly states what changes. Omit leading and trailing spaces.
- **Hardware** tags start with an uppercase letter or digit and can also contain
  `.`, `_`, `+` or `-`. Use uppercase except for `Intel`, `Apple`, `Huawei` and `Ascend`.

GitHub's default `Revert "original title"` format is also accepted.
If **Check PR title** fails, edit the title to rerun the check without a new commit.
