# Agent skills for SpPy

Public agent skills vendored into `.agents/skills/` for contributors and coding agents working on this repository.

When any skill conflicts with `AGENTS.md` or repository rules (for example, using `uv run --locked`, `mypy` instead of `ty`, keeping SciPy optional, preserving explicit stored zeros, and avoiding Hypothesis timing deadlines), `AGENTS.md` takes precedence.

## Installed skills

| Skill | Source | License | Purpose |
| --- | --- | --- | --- |
| `uv` | [astral-sh/agent-plugins](https://github.com/astral-sh/agent-plugins) | MIT (dual MIT / Apache-2.0) | `uv` project, lockfile, and tool workflows |
| `ruff` | [astral-sh/agent-plugins](https://github.com/astral-sh/agent-plugins) | MIT (dual MIT / Apache-2.0) | Ruff linting and formatting workflows |
| `numpy-best-practices` | [mindrally/skills](https://github.com/mindrally/skills) | Apache-2.0 | NumPy array programming, dtypes, memory layout, and vectorization |
| `python-testing-patterns` | [wshobson/agents](https://github.com/wshobson/agents) | MIT | `pytest` fixtures, parametrization, and testing patterns |
| `python-type-safety` | [wshobson/agents](https://github.com/wshobson/agents) | MIT | Type annotations, generics, protocols, and `mypy` checking |
| `property-based-testing` | [trailofbits/skills](https://github.com/trailofbits/skills) | CC-BY-SA-4.0 | Designing and reviewing Hypothesis property-based tests |
| `cmake` | [mohitmishra786/low-level-dev-skills](https://github.com/mohitmishra786/low-level-dev-skills) | MIT | Modern target-first CMake patterns |
| `sanitizers` | [mohitmishra786/low-level-dev-skills](https://github.com/mohitmishra786/low-level-dev-skills) | MIT | ASan/UBSan flags and report interpretation |
| `openmp` | [mohitmishra786/low-level-dev-skills](https://github.com/mohitmishra786/low-level-dev-skills) | MIT | OpenMP shared-memory parallelism and common pitfalls |

Full upstream license texts are stored in `LICENSES/`.

## Refresh notes

- `property-based-testing` omits `agents/openai.yaml`, `assets/`, and `README.md` (plugin eval docs).
- `linux-perf` and `python-packaging` were skipped due to elevated skills.sh Snyk security audit ratings.
- `debugging-and-error-recovery` and `performance-optimization` were skipped to avoid medium Snyk flags and generic overlap with `AGENTS.md`.
