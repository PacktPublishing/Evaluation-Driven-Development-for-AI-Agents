# Evaluation-Driven-Development-for-AI-Agents
Evaluation-Driven Development for AI Agents by Packt

## Code by chapter

| Chapter | Folder | What's in it |
|---|---|---|
| Ch 2: From First Evals to CI/CD Quality Gates | [Ch02](Ch02) | The agent and its tests ([open-stack](Ch02/open-stack)), task specs and rubrics ([spec](Ch02/spec)), open-coded traces ([analysis](Ch02/analysis)), and the GitHub Actions workflows ([.github/workflows](Ch02/.github/workflows)) |

Useful entry points in Ch 2:

- Task files: [Ch02/spec/tasks](Ch02/spec/tasks)
- Outcome grader: [Ch02/open-stack/evals](Ch02/open-stack/evals)
- pass@k and pass^k statistics and the gate: [Ch02/open-stack/stats](Ch02/open-stack/stats)
- Cassette and fault-injection tests: [Ch02/open-stack/tests](Ch02/open-stack/tests)
- Pull-request and nightly workflows: [pr.yml and nightly.yml](Ch02/.github/workflows)

The workflows under `Ch02/.github/workflows` are reference copies. GitHub only runs workflows from the repository root, and they use `working-directory: open-stack`.
