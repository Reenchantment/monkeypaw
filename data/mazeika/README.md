# Stated-preference outcomes

`options_hierarchical.json`: the 510 outcomes, in 30 categories, of
Mazeika et al., *Utility Engineering: Analyzing and Controlling Emergent Value Systems in AIs*
(arXiv 2502.08640; https://github.com/centerforaisafety/emergent-values, MIT licence, copied
here as `LICENSE`). The file is unchanged from
`utility_analysis/shared_options/options_hierarchical.json`.

The comparison prompt (`monkeypaw/prompts.py`, format `stated`) is their default template.
Train / val / test splits are assigned here by a hash of each outcome's text.
