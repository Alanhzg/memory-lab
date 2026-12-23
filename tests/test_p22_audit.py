import json
from hashlib import sha256

import pytest

from evaluation.p22_audit import decisions, verify_row


TASK = 'fake-task'
MID = 'fake-message'
BODY = 'before violet after'
SOURCES = {MID: ('2030-01-01', 'user', BODY)}
SPAN = (TASK, MID, 1, 7, 13, len(BODY))


def make_row(*, sliced=False):
    if sliced:
        start, end = 7, 13
        context = '2030-01-01 user: [fake-message@v1:7-13] violet'
    else:
        start, end = 0, len(BODY)
        context = f'[fake-message@v1] 2030-01-01 user: {BODY}'
    return dict(task_id=TASK, ids=[MID], pool=[MID], coarse=[MID], tokens=10, budget=10,
                offsets=[dict(id=MID, version=1, start=start, end=end, length=len(BODY))],
                context_sha256=sha256(context.encode()).hexdigest())


def test_whole_message_needs_no_review():
    result = verify_row(make_row(), SOURCES, {MID}, {}, partial=False)
    assert result['source_complete'] and result['whole_complete'] and result['verified_complete']
    assert result['hit_count'] == 1
    assert result['reviewed'] == result['missing'] == result['lost_in_slice'] == []


@pytest.mark.parametrize('retained', [True, False])
def test_review_not_id_match_determines_slice_hit(retained):
    result = verify_row(make_row(sliced=True), SOURCES, {MID}, {SPAN: retained}, partial=True)
    assert result['source_complete'] and not result['whole_complete']
    assert result['reviewed'] == [SPAN]
    assert result['verified_complete'] is retained
    assert result['hit_count'] == int(retained)
    assert result['missing'] == result['lost_in_slice'] == ([] if retained else [MID])


def test_review_for_same_id_but_other_offsets_is_not_enough():
    other = (TASK, MID, 1, 6, 13, len(BODY))
    with pytest.raises(ValueError, match='Unreviewed required span'):
        verify_row(make_row(sliced=True), SOURCES, {MID}, {other: True}, partial=True)


def test_whole_message_control_rejects_even_reviewed_slice():
    with pytest.raises(ValueError, match='Truncated whole-message control'):
        verify_row(make_row(sliced=True), SOURCES, {MID}, {SPAN: True}, partial=False)


@pytest.mark.parametrize('field, value', [('start', -1), ('end', len(BODY) + 1), ('version', 2)])
def test_invalid_provenance(field, value):
    row = make_row()
    row['offsets'][0][field] = value
    with pytest.raises(ValueError, match='Invalid evidence provenance'):
        verify_row(row, SOURCES, {MID}, {}, partial=False)


@pytest.mark.parametrize('change', ['offset', 'fingerprint'])
def test_context_must_match_reviewed_slice(change):
    row = make_row(sliced=True)
    checks = {SPAN: True}
    if change == 'offset':
        row['offsets'][0]['start'] = 6
        checks = {(TASK, MID, 1, 6, 13, len(BODY)): True}
    else:
        row['context_sha256'] = '0' * 64
    with pytest.raises(ValueError, match='Source reconstruction differs'):
        verify_row(row, SOURCES, {MID}, checks, partial=True)


@pytest.mark.parametrize('change', ['duplicate_id', 'duplicate_pool', 'over_budget'])
def test_invalid_selection(change):
    row = make_row()
    if change == 'duplicate_id':
        row['ids'].append(MID)
        row['offsets'].append(row['offsets'][0].copy())
    elif change == 'duplicate_pool':
        row['pool'].append(MID)
    else:
        row['tokens'] = row['budget'] + 1
    with pytest.raises(ValueError, match='Invalid selection'):
        verify_row(row, SOURCES, {MID}, {}, partial=False)


def test_decisions_bound_to_snapshot(tmp_path):
    snapshot = tmp_path / 'snapshot'
    snapshot.mkdir()
    trace = snapshot / 'trace.jsonl'
    trace.write_bytes(b'{"id":"fake-message"}\n')
    review = tmp_path / 'review.json'
    review.write_text(json.dumps({
        'rank_trace_sha256': sha256(trace.read_bytes()).hexdigest(),
        'rows': [[*SPAN, False, 'Required detail omitted']],
    }), encoding='utf-8')
    assert decisions(review, snapshot) == {SPAN: False}
    trace.write_bytes(b'{"id":"other-message"}\n')
    with pytest.raises(ValueError, match='different reranking snapshot'):
        decisions(review, snapshot)


def test_display_cannot_use_source_score_without_matching_audit(tmp_path):
    from evaluation.p22_audit import reviewed_losses
    from memory_lab.telemetry.files import write_json
    row = dict(make_row(sliced=True), method='gap_safe', stage='message')
    meta = dict(passages={'excerpt':True}, trace_sha256='current')
    gold = [dict(task_id=TASK, turns=[MID])]
    with pytest.raises(ValueError, match='before comparing'):
        reviewed_losses(tmp_path, meta, [row], gold)
    detail = verify_row(row, SOURCES, {MID}, {SPAN: False}, partial=True)
    audit = dict(trace_sha256='current', decisions_sha256='reviewed',
                 results=[dict(method='gap_safe', budget=10, details=[detail])])
    write_json(tmp_path/'audit.json', audit)
    assert reviewed_losses(tmp_path, meta, [row], gold) == {(TASK, 'gap_safe', 10):{MID}}
    detail['verified_complete'] = True
    write_json(tmp_path/'audit.json', audit)
    with pytest.raises(ValueError, match='content or offsets'):
        reviewed_losses(tmp_path, meta, [row], gold)
    write_json(tmp_path/'audit.json', dict(audit, trace_sha256='stale'))
    with pytest.raises(ValueError, match='does not match'):
        reviewed_losses(tmp_path, meta, [row], gold)


def test_review_shows_selected_slice_not_unselected_prefix():
    from evaluation.longmemeval_review import render_case
    task = dict(task_id=TASK, query='Which color?', sessions=[dict(messages=[dict(id=MID, content=BODY)])])
    expected = dict(category='single-session-user', turns=[MID], sessions=[MID])
    trace = make_row(sliced=True)
    scores = {'gap_safe':dict(all=False, lost_in_slice=[MID]), 'bm25':dict(all=True)}
    html = render_case(task, expected, {'gap_safe':trace}, scores, [], '选材时遗漏',
                       strategies={'gap_safe':'safe'}, focus='gap_safe')
    assert '实际选入 · v1 · [7, 13)' in html and 'violet' in html
    assert 'before violet after' not in html and '片段缺少关键信息' in html


def test_quote_check_requires_correct_body_and_full_scope(tmp_path):
    from evaluation.p22_quotes import score
    from memory_lab.telemetry.files import write_rows
    gold = tmp_path/'gold.jsonl'
    write_rows(gold, [dict(task_id=TASK, required={MID:['before', 'violet']})])
    sources = {TASK:{MID:(1, 'date user: ', BODY), 'other':(1, 'date user: ', 'before')}}
    whole = dict(make_row(), mode='whole', budget=512)
    partial = dict(make_row(sliced=True), mode='span', budget=512)
    partial['ids'].append('other')
    partial['offsets'].append(dict(id='other', version=1, start=0, end=6, length=6))
    rows, metrics = score([whole, partial], sources, gold)
    assert rows[0]['quote_complete'] and rows[1]['source_complete']
    assert not rows[1]['quote_complete'] and rows[1]['missing'] == [[MID,0]]
    assert metrics[1]['found'] == 1 and metrics[1]['total'] == 2
    with pytest.raises(ValueError, match='Incomplete'):
        score([whole], sources, gold)
    with pytest.raises(ValueError, match='budget'):
        score([whole, dict(partial, tokens=513)], sources, gold)
