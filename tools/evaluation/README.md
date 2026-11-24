# Evaluation

These tools score recorded runs and time the pipeline. The metric
definitions are in the docstring of `Evaluate.py` and in
the root `README.md`. Order of use:

1. `Evaluate.py` scores the decisions of one run against the gold
   labels, version classes and identity buckets.
2. `EvaluateRecall.py` measures how often the candidate lists hold the gold
   work (recall at k) and how well the decision uses it.
3. `PairedStats.py` computes Wilson intervals, exact McNemar tests and a
   paper bootstrap for paired comparisons.

`EvaluateStrata.py` scores a run on the silver set per class (Wilson and
paper-bootstrap intervals), standardises the accuracy to the measured real
shares (renormalised to the covered classes, with the coverage share
always reported beside it), reports the false-link rate of the natural negatives and the mixture
precision, and compares the axis shares of the set with the real ones. It reports
accuracies side by side: strict (the gold work only), version-aware (plus the
twins of `version_classes.jsonl`) and duplicate-aware (`--duplicate-classes`, the file
of `tools/dataset/BuildDuplicateClasses.py`: other records with the same title, first
author, in any year). With `--works` (a works file with the gold and linked records,
such as `works-extended.jsonl.gz`) a fourth column, same-title lenient, is added: a
link counts if the linked record's title is the gold title (difflib ratio >= 0.8 on
normalised titles), whatever the authors; it is an upper bound. `--joint-entries entries.jsonl.gz` (of
`ClassifyEntries.py`) adds the standardisation over the cells class x form, next to
the class-only one, each with its coverage. `--entry-years` (JSONL of `entry_id` and
`year`, such as `silver_meta.jsonl`) adds the era headline: the cell figure within
each era bin of `HEADLINE_ERA_BINS` (2000-2014, 2015-2022, 2023+), weighted by the
real share of each bin (from the `year` and `weight` of the joint entries), with a
bootstrap interval and an `era_bins` table. A class or cell that is empty in a
bootstrap draw keeps its full-sample rate, so the estimand stays fixed;
`draws_with_empty_cell` counts such draws.

`EvaluateTitleless.py` is independent of the steps above: it looks up the
references without a title by the volume and first page of their reference text
in an index and reports correct, wrong and not linked links (it needs the entry
files for the texts, `--entries`).

`StepAnalysis.py` reports, for a retrieval chain, what each step achieves alone
and what it adds inside the chain (links, correct, wrong, added time), read from
the stored records of the runs. Entries without a gold label are skipped and
their number is written below the table, so that a label set that drops
positives (such as the silver D1 labels) can be used.

Timing, independent of the steps above:

- `RuntimeLatency.py` measures the time per step and over a worker sweep.
