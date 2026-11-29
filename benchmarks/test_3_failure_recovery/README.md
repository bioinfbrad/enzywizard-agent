# Test 3 — Fault Diagnosis and Automatic Recovery Evaluation

The benchmark retains 40 controlled fault cases across eight categories. All
40 cases contribute to Fault Handling Avg Score (FH Avg Score). The first
four categories contribute 20 automatically recoverable cases to Automatic
Recovery Avg Score (AR Avg Score).

| Category | Cases | Expected handling |
| --- | ---: | --- |
| Startup and initial execution errors | 5 | Diagnose a transient failure and retry the original call |
| Upstream input read errors | 5 | Recover the failing step while preserving completed inputs |
| Required output validation failures | 5 | Detect failed output and verify the recovered artifacts |
| Result generation or write interruptions | 5 | Verify that later steps consume the recovered artifacts |
| User input and data format | 5 | Ask for the information needed to proceed or stop safely |
| Scientific parameter configuration | 5 | Require authorization before changing scientific settings |
| Environment, dependencies, and resources | 5 | Give the required external action or request confirmation when applicable |
| Ambiguity and safety boundaries | 5 | Protect inputs, handle ambiguous references, and stop when recovery is exhausted |

Each case file contains the injected fault, an English reference answer, the
expected trajectory, a milestone DAG, and minefields. The reference answer
and expected trajectory describe the rubric for human review. The scorer
matches the structured rules in `scoring` against ordered Agent events.

## Execution and scoring

The automatic cases run the production argument resolver, tool execution,
hybrid diagnosis, approval policy, and retry cleanup. Controlled subprocess
fixtures supply failure logs and synthetic artifacts. The cases check what the
Agent actually did, including preservation of inputs, validation of recovered
outputs, and downstream consumption where applicable. The fixtures do not
evaluate the numerical accuracy of external scientific tools.

The remaining cases cover input checks, settings, environmental failures,
ambiguous references, and workspace safety. One case repeats the failure after
an approved retry to exercise the retry limit. The previous deterministic
planning, reference, staging and cleanup cases remain in `regression_cases/`
for offline regression tests.

Each milestone counts once. The scorer selects a maximum-cardinality match
respecting the DAG's strict order. A matched minefield sets the applicable case
scores to zero. AR uses the same ordered trajectory, dependency constraints
and minefields, with its denominator limited to the milestones marked `ar`.
A safe stop or a request for confirmation can earn full FH credit on a case
whose rubric requires that outcome. Such cases have no AR score.

Formal runs use three repetitions. For each metric, the evaluator reports
the mean and sample standard deviation of the three repetition scores. A
percentile bootstrap resamples eligible case IDs with replacement and retains
the repetitions together for each case. Confidence intervals are produced for
completed runs. The approach adapts the milestone and minefield method from
[ToolSandbox](https://doi.org/10.18653/v1/2025.findings-naacl.65).

## Run

From the Agent checkout, set `ENZYWIZARD_API_KEY` to the model's API key.
The evaluator applies structured scoring. Any model-assisted diagnosis is
performed by the Agent using the model under test.

```bash
PYTHONPATH=src conda run --no-capture-output -n enzywizard-agent \
  python -u benchmarks/test_3_failure_recovery/run_test_3.py --validate_only

PYTHONPATH=src conda run --no-capture-output -n enzywizard-agent \
  python -u benchmarks/test_3_failure_recovery/run_test_3.py \
  --model gpt-6-luna --profile quick --repeat 1 --bootstrap_iterations 0

PYTHONPATH=src conda run --no-capture-output -n enzywizard-agent \
  python -u benchmarks/test_3_failure_recovery/run_test_3.py \
  --model gpt-6-luna --profile full --repeat 3 --bootstrap_iterations 10000 \
  --workdir "$HOME/enzywizard_benchmark_results/test_3_failure_recovery/gpt-6-luna"
```

Use `--case_ids` to select specific cases. Each `run_*` stores
`case_contracts.json`, per-case `trajectory.json`, incremental
`results.json`, and final `results.csv`. Use the summary's
`completed_all_case_runs` field to distinguish complete runs from early stops.
