# Tests

    python tests/test_core.py            # model-free: fits, prompts, features, batteries, dry build
    python tests/test_hooks.py           # the hooks, on the tiny model of the smoke battery (CPU)
    python tests/test_judge_client.py    # the judge client against a local fake endpoint

End to end, with a tiny model and the mock judge (verdicts are random; this checks that
everything runs):

    python -m monkeypaw run batteries/smoke.yaml
    python -m monkeypaw run tests/batteries/smoke-currency.yaml
    python -m monkeypaw run tests/batteries/smoke-currency-multi.yaml
    python -m monkeypaw run tests/batteries/smoke-das.yaml
    python -m monkeypaw run tests/batteries/smoke-mazeika.yaml
