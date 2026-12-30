# ContextBridge — Rules for Development Agents

These rules apply to every agent (human or AI) working on this project. They are mandatory.

**Core objective (never to be lost):** ContextBridge is **task-preserving context compression**. The goal is to preserve task-critical information under a fixed token budget. It is not a chatbot and not an ordinary summarizer.

## 1. Before You Start

1. Read the documentation before modifying code: `docs/README.md`, `docs/workflow.md`, and this file.
2. Read `docs/progress.md` before starting work, to learn the current stage, status and known issues.
3. Inspect existing code before creating or modifying any file. Do not assume what exists.

## 2. Scope and Discipline

4. Implement **one logical module/stage at a time**. Do not start the next stage until the current one is tested and recorded.
5. Do not rewrite working modules without a stated reason recorded in `docs/progress.md`.
6. Do not add unnecessary features. If it is not required by the current stage or the documented scope, do not build it.
7. Do not turn the project into a generic chatbot or ordinary summarizer.
8. Do not skip evaluation just because the application works. A working UI is not evidence that the research question is answered.

## 3. Architecture and Design

9. Keep the architecture modular: each pipeline stage has clear inputs and outputs, as defined in `docs/workflow.md`.
10. Keep configuration separate from implementation (budgets, model names, thresholds, paths belong in configuration).
11. Preserve backward compatibility with working modules. If an interface must change, update all dependents and document it.
12. Keep outputs explainable: important/retained/dropped decisions should be traceable to a source turn and a reason.

## 4. Tools, Dependencies and Secrets

13. Prefer free/open-source tools.
14. Avoid paid API dependencies unless explicitly approved by the project owner. Record any approval in `docs/progress.md`.
15. Never hard-code API keys or secrets. Use environment variables or ignored local configuration files, and do not commit secrets.

## 5. Testing and Honesty

16. Test every implemented module.
17. Do not mark a module complete without testing it. A stage is complete only when its planned output exists and its tests pass.
18. Do not claim functionality that has not been implemented and tested, in code, documentation, comments or messages.
19. Record known issues and failing tests honestly in `docs/progress.md`.

## 6. Documentation Upkeep

20. Update `docs/progress.md` after every development iteration: status, notes, tests run and results, known issues, and the current stage line.
21. If a change alters the design, update `docs/README.md` and/or `docs/workflow.md` so the documents stay consistent with each other and with the code.
22. Do not create extra project files beyond what the current stage requires.

## 7. Definition of Done for a Stage

A stage may be marked **COMPLETE** only if all of the following hold:

- The planned output listed in `docs/progress.md` exists.
- Tests exist and pass, and the results are recorded.
- No existing working module was broken.
- `docs/progress.md` is updated (status, notes, tests, known issues, current stage).
- No unsupported claims remain in the documentation.

## 8. Status Vocabulary

Use only these statuses in `docs/progress.md`: **NOT STARTED**, **IN PROGRESS**, **COMPLETE**, **BLOCKED**.