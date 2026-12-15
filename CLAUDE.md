
## Before a PR

- A failing check gets at most 3 fix rounds. Then stop and ask the maintainer, with what failed, where, and the evidence.
- Never retry a flaky test or sleep around it. Find the root cause, or delete the test and explain why in the commit.
- A PR never modifies the checks or rules that judge it; the merge gate reads `REVIEW.md` from the base branch, never the PR head.
- Review focus: `REVIEW.md`. Running SimSteer for verification: `.claude/skills/verify/SKILL.md`.
