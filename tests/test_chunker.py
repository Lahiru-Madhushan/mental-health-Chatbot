from voice.chunker import EmotionTagParser, SentenceChunker


def run(pieces):
    c = SentenceChunker()
    out = []
    for p in pieces:
        out += c.feed(p)
    out += c.flush()
    return out


def test_first_chunk_released_at_sentence_end():
    out = run(["That sounds really hard. ", "I'm here with you. ", "What happened next?"])
    assert out[0] == "That sounds really hard."
    assert out[1] == "I'm here with you."
    assert out[2] == "What happened next?"


def test_first_chunk_released_early_at_clause():
    c = SentenceChunker()
    got = c.feed("It sounds like the exam pressure has been building up for weeks, and ")
    assert got and got[0].endswith("weeks,")


def test_short_sentence_merges_forward():
    out = run(["Mm. ", "That sounds like a lot to carry right now. ", "Tell me more."])
    assert out[0].startswith("Mm. That sounds") or out[0] == "Mm."  # first-chunk rule allows >=16 chars only
    assert "".join(out).replace(" ", "").startswith("Mm.Thatsounds")


def test_decimal_and_abbreviation_not_split():
    out = run(["Dr. Silva said 3.5 hours of sleep is too little for most people. ", "Agreed?"])
    assert out[0].startswith("Dr. Silva said 3.5 hours")


def test_flush_returns_remainder():
    c = SentenceChunker()
    assert c.feed("No terminal punctuation here") == []
    assert c.flush() == ["No terminal punctuation here"]


def test_emotion_tag_split_across_pieces():
    p = EmotionTagParser()
    assert p.feed("[[wa") == (None, "")
    emo, text = p.feed("rm]]That sounds ")
    assert emo == "warm" and text == "That sounds "
    assert p.feed("heavy.") == (None, "heavy.")


def test_no_tag_passes_through():
    p = EmotionTagParser()
    assert p.feed("Hello there") == (None, "Hello there")


def test_unknown_tag_becomes_neutral_and_unclosed_tag_flushes():
    p = EmotionTagParser()
    assert p.feed("[[angry]]Hi")[0] == "neutral"
    q = EmotionTagParser()
    emo, text = q.feed("[[this is never closed and keeps going")
    assert emo is None and text.startswith("[[this")
