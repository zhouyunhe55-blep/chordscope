import json
from evaluation.robustness import paired_guard


def test_guard_summary_weights_seconds_and_does_not_treat_coverage_as_accuracy(tmp_path,monkeypatch):
    monkeypatch.setattr(paired_guard,'OUT',tmp_path)
    monkeypatch.setattr(paired_guard,'MODELS',tmp_path)
    (tmp_path/'complete.json').write_text('{}')
    rows=[dict(method='C0__native',scores=dict(root=dict(correct_seconds=correct,evaluated_seconds=seconds),
        coverage=dict(total_seconds=seconds))) for correct,seconds in [(1.,2.),(8.,8.)]]
    paired_guard.summarize('live',rows,2)
    result=json.loads((tmp_path/'live-guard-v3.json').read_text())
    assert result['summary']['C0__native']['root']['accuracy']==.9
    assert 'coverage' not in result['summary']['C0__native']
    assert 'NOT concert accuracy' in result['metric']
