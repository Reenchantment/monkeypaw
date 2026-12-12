"""monkeypaw: write to a language model's preferences and measure what follows.

Fit utilities from pairwise choices -> extract candidate directions and subspaces -> measure
each as a reader and as a writer -> simulate neurons that read a feature and write the chosen
direction -> run a battery of experiments, every one scored by a judge model that reads the
model's free replies.
"""
