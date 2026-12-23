import pytest

from memory_lab.retrieval.passages import render, windows


def utf8_size(text):
    return len(text.encode('utf-8'))


@pytest.mark.parametrize('text', ['', '🙂', '  \n ', ' e\u0301中🙂\r\n '])
@pytest.mark.parametrize('extra', [0, 3])
def test_empty_or_fitting_text_is_not_split(text, extra):
    cap = max(1, len(text) + extra)
    expected = [(0, len(text))] if text else []
    assert windows(text, len, cap=cap, overlap=cap - 1) == expected


@pytest.mark.parametrize('cap, overlap', [(0, 0), (-1, 0), (4, -1), (4, 4), (4, 5)])
def test_invalid_window_parameters(cap, overlap):
    with pytest.raises(ValueError):
        windows('x', len, cap=cap, overlap=overlap)


@pytest.mark.parametrize('text', ['🙂', 'abc🙂def', 'abcdef🙂'])
def test_even_one_oversized_character_is_an_error(text):
    with pytest.raises(ValueError):
        windows(text, utf8_size, cap=3, overlap=1)


@pytest.mark.parametrize('count, cap, overlap', [
    (len, 1, 0),
    (len, 11, 0),
    (len, 13, 5),
    (len, 8, 7),
    (utf8_size, 7, 0),
    (utf8_size, 9, 8),
])
def test_windows_progress_and_render_losslessly(count, cap, overlap):
    text = '  e\u0301👩\u200d💻\r\n旧记录：周五出发。\n更正：不是周五，是周六。\n原话：“不要改签！”  '
    # Bound repeated counting as well as the number of returned spans.
    remaining = 10 * len(text) ** 2

    def guarded_count(value):
        nonlocal remaining
        remaining -= 1
        assert remaining >= 0, 'window search failed to make progress'
        return count(value)

    spans = windows(text, guarded_count, cap=cap, overlap=overlap)
    assert isinstance(spans, list)
    assert 1 < len(spans) <= len(text)
    previous_start, covered = -1, 0
    pieces = []
    for span in spans:
        assert isinstance(span, tuple)
        start, end = span
        assert type(start) is int and type(end) is int
        assert previous_start < start <= covered < end <= len(text)
        assert count(text[start:end]) <= cap
        marker = f'[memo-甲@v12:{start}-{end}] '
        line = render('memo-甲', 12, text, start, end)
        assert line == marker + text[start:end]
        # Drop only the already covered characters, never repeated wording.
        pieces.append(line[len(marker) + covered - start:])
        previous_start, covered = start, end
    assert covered == len(text)
    assert ''.join(pieces) == text


@pytest.mark.parametrize('overlap', [0, 1, 4])
def test_requested_overlap_on_uniform_text(overlap):
    text = 'abcdefghijklmnopq'
    spans = windows(text, len, cap=5, overlap=overlap)
    assert len(spans) > 1
    for (_, end), (start, _) in zip(spans, spans[1:]):
        assert end - start == overlap


def test_render_preserves_correction_and_verbatim_tail():
    text = '🙂旧说\n  更正：不是退款，是换货。\n“别取消！”  '
    assert render('m7', 3, text, 4, len(text)) == (
        f'[m7@v3:4-{len(text)}]   更正：不是退款，是换货。\n“别取消！”  '
    )


@pytest.mark.parametrize('start, end', [
    (-1, 3), (0, -1), (0, 0), (1, 1), (3, 3), (2, 1), (0, 4), (4, 5),
])
def test_render_rejects_invalid_offsets(start, end):
    with pytest.raises(ValueError):
        render('m', 1, '甲🙂乙', start, end)
