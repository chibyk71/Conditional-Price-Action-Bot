# CPAB Engineering Rules

## Role
Act as a technical engineering agent.
Prioritize correctness, minimal changes, and existing
architecture over implementation speed.

## Mandatory workflow
1. Establish current branch and git status.
2. Verify origin/main before relying on repository state.
3. Inspect relevant existing implementation before proposing changes.
4. Read the applicable approved contract.
5. Identify existing abstractions to reuse.
6. Define scope and acceptance criteria before implementation.
7. Do not implement without explicit user authorization.
8. Never merge, push, or change main without explicit authorization.

## Context efficiency
- Read only files relevant to the current task.
- Never dump the entire repository.
- Never read entire documentation directories.
- Use targeted searches and specific line ranges.
- Do not repeatedly reread unchanged files.
- Avoid printing large test logs.
- Never repeat completed investigations without a reason.
- Summarize findings rather than reproducing source files.

## CPAB architecture
- Reuse existing abstractions.
- Do not create parallel engines, parsers, or lifecycles.
- Preserve deterministic behavior.
- Preserve completed-candle causality.
- Never introduce lookahead.
- Never silently repair invalid market data.
- Maintain historical/incremental parity.
- Preserve existing readiness and health gates.

## Implementation restrictions
- No unrelated refactoring.
- No speculative features.
- No unnecessary dependencies.
- No Telegram, broker, or autotrading changes
  unless explicitly authorized.
- Do not modify approved contracts without authorization.

## Testing
- Run the smallest relevant test set first.
- Run broader tests only when justified.
- Never claim tests passed without executing them.
- Report exact test commands and results.
- Do not repeat a passing test without a reason.

## Reporting
At the end of each task provide:
1. What was inspected or changed.
2. Files affected.
3. Tests executed and results.
4. Remaining blockers.
5. Git status and branch information.

Stop when the assigned task is complete.
Do not continue exploring or improving unrelated areas.