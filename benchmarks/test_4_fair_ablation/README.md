# Test 4 — Domain Concept Definition Evaluation

This standalone benchmark reuses the 60 fixed report tasks and 45 reports
from the rebuilt interpretation benchmark. Its local `cases/` and
`resources/` directories contain the inputs. Every case fixes one ontology
term, its reference definition, and an English follow-up that asks for its
definition in natural language. Follow-ups vary by case, including when the
same term appears more than once. All conditions and repetitions use the same
follow-up for a given case. The cases cover 45 distinct ontology terms.

Each repetition starts a fresh Agent session. It runs the original report
task, including the original second turn where present, then sends
the case's definition question through the Agent's normal routing and
answer nodes. The original turns are archived in the same session. The
specified `--ontology_mode` applies throughout the conversation.

## Scoring

Concept Definition Accuracy (CDA) is the number of correct final definitions
divided by the number of applicable cases. Claude Haiku 5.5 gives a binary
judgment for the final definition. The Judge uses the full ontology reference
definition. Equivalent wording earns full credit when it conveys the complete
core meaning without a substantive error. A missing definition scores zero.
The evaluator retries an invalid Judge decision once on the same answer.
An unavailable review scores zero, stays in the CDA denominator, and is
counted in `missing_reviews_scored_as_zero`. Review coverage is marked
incomplete. The bootstrap samples the same case IDs across repetitions and
includes those zeros. The three-condition comparison requires a result row
for every selected case and repetition and valid retrieval audits. Original
report answers supply conversation history.

The task follows contextual definition generation and semantic answer
equivalence. [Generationary](https://doi.org/10.18653/v1/2020.emnlp-main.585)
and [Answer Equivalence](https://doi.org/10.18653/v1/2022.emnlp-main.20).

Report CDA per repetition, then its mean and sample standard deviation.
The 95% percentile bootstrap samples case IDs with replacement and retains
all repetitions of each sampled case. The condition comparison uses the
same case clusters for both CDA differences.

## Run

Set `ENZYWIZARD_API_KEY` for the Agent model and `ANTHROPIC_API_KEY` for
Claude. Run from the Agent checkout.

```bash
PYTHONPATH=src conda run --no-capture-output -n enzywizard-agent \
  python -u benchmarks/test_4_fair_ablation/run_test_4.py --validate_only

PYTHONPATH=src conda run --no-capture-output -n enzywizard-agent \
  python -u benchmarks/test_4_fair_ablation/run_test_4.py \
  --model gpt-6-luna --ontology_mode retrieve --profile full --repeat 3 \
  --bootstrap_iterations 10000 \
  --workdir "$HOME/enzywizard_benchmark_results/test_4_fair_ablation/gpt-6-luna/retrieve"
```

Use `--case_ids` for selected cases. Run `off`, `control`, and `retrieve`
separately with matching cases, model settings, Judge and repetition count.
Compare the three finished runs with:

```bash
python benchmarks/test_4_fair_ablation/compare_conditions.py \
  --off /path/to/off/results.json --control /path/to/control/results.json \
  --retrieve /path/to/retrieve/results.json --bootstrap_iterations 10000
```

The comparator reports CDA and its paired differences. Audit metadata records
matched terms and source hashes by turn, target injection coverage, and the
control count relative to retrieval for that condition's input. Test 4
excludes the target term from control injection throughout that case,
including the original report turns. Comparison
rejects a control run if a target term was injected or its count is invalid.
A missed retrieval stays in the evaluation denominator.

## Blind review

Each run writes `results.json`, `results.csv`, per-case conversation and
retrieval records, and `human_review.json` and `judge_review.json`. The
blind sample uses 20% of first-repetition case IDs, rounded up. Equal
seeds and selected IDs yield the same sample across conditions. Give
the expert only the human file. It includes the reference definition. Fill in
each `score` with 0 or 1.

```bash
python benchmarks/test_4_fair_ablation/review_agreement.py /path/to/run_directory
```

The command writes exact agreement and Cohen's κ to `review_agreement.json`.
