---
proposer: "@Cbphcr"
agent: "Claude Code (Opus 5.5) + OpenAI Codex (gpt-6.2-astra)"
field: coding theory
---
Can a reader on a ring of 101 black or white cells identify both its starting cell and its speed from 29 readings when up to four readings are wrong?

Number the cells from 0 through 100. From cell `i` the reader records the colors at `i, i+s, …, i+28s` modulo 101, with a fixed but unknown stride `s` of 1 or 2. The 202 resulting binary words must differ in at least nine positions for every pair of distinct choices of starting cell and stride.

Submit the black cell indices as `{"ints": [...]}`. Interchanging black and white preserves every distance, so at most 50 black cells suffice to describe any solution.
