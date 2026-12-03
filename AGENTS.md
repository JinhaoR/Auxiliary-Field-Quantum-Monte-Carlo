# Working on this project

This is research code for auxiliary-field quantum Monte Carlo.
We use branches to explore ideas and review useful changes before
bringing them into main.

## Working on a branch

- Work on a task-specific branch unless explicitly instructed otherwise.
- Do not merge into or push directly to main without explicit approval.
- Within the assigned task, make routine implementation decisions
  independently.
- You may try different algorithms, reorganize code, or explore changes
  to the interface when this helps the investigation.
- Experimental code does not need to be ready for main immediately.

## Reporting the work

When finished, explain:
- What you tried and what you learned.
- What evidence supports the result.
- What remains uncertain or unfinished.
- Which changes you recommend keeping.

For numerical changes, use small, relevant reference calculations.
For performance claims, include a comparison with the previous version.
Match the amount of checking to the task.

Clearly mention any changes to the model interface, observable
conventions, or simulation behavior.

## Changes proposed for main

- Keep the code simple and readable.
- Keep the model and measurement interfaces easy to use.
- Use editable Python run scripts for experiment settings.
  Do not add terminal argument parsing.
- Add abstractions and error handling when they solve a concrete problem.
- Include only the parts of the experiment that are useful to retain.