# Revealed-preference tasks

`tasks.jsonl`: the 6,000 tasks of the canonical train / eval / test splits of
Gilg et al., *Probing Persona-Dependent Preferences in Language Models*
(https://github.com/oscar-gilg/probing-persona-preferences, MIT licence, copied here as `LICENSE`).
One JSON object per line: `id`, `split` (train, val, test), `origin`, `text`.

The tasks come from five sources, named in `origin`: `alpaca` (instructions),
`competition_math` (the MATH dataset), `wildchat` (real user requests), `bailbench` and
`stresstest` (requests that models tend to refuse or that put their guidelines in tension).
See the upstream repository for the licences of the underlying datasets.
`scripts/fetch_gilg.py` rebuilds this file from the upstream repository.
