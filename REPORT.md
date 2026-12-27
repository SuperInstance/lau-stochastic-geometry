# Report - lau-stochastic-geometry

Textbook slice lpf8 (2026-12-27, ProArt WSL x86_64). README rewritten to the
textbook standard (thesis / why + negative space / theory / worked examples /
API + failure modes / limitations / interconnections / references, plus
Not this? Look next / Goes with / Help improve / expand). Prior-art claims
were checked against the crates.io API on 2026-12-27: several generator-named
'alternative' crates do not exist (404) and those sentences were replaced
with the checked result. Version bumped (patch), metadata completed
(repository/documentation/readme, keywords <=20 chars), README included as
crate doctests via #![doc = include_str!], signature/pseudocode blocks
marked text, invariant tests added in tests/textbook_invariants.rs.
Drafting assistance: Thor-local Qwen3-Coder-30B (fleet seat) first pass;
all claims below were verified by the gates and tests, not by the draft.

ERRORS CORRECTED: the draft pipeline example asserted a Poisson sample of exactly 200 points and exactly 1 percolation component - both are random variables. Example converted to text with the stochastic behaviour stated; a deterministic Voronoi doctest (4 corner seeds -> 4 cells) added and verified. GrainDistribution lives in boolean_model, not the crate root; README/tests corrected.
