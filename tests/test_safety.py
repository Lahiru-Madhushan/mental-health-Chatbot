import pytest

from voice.safety import assess_text


@pytest.mark.parametrize("text", [
    "I want to kill myself",
    "i'm thinking about ending my life tonight",
    "I don't want to live anymore",
    "I have been planning to die",
    "I took too many pills",
    "I think about suicide a lot",
    "I want to hurt myself",
    "there is no reason to go on",
    "I wanna die",
])
def test_high(text):
    assert assess_text(text).level == "high", text


@pytest.mark.parametrize("text", [
    "I would never kill myself",
    "my friend tried to commit suicide last year",
    "I'm not suicidal, just exhausted",
    "she said she wanted to end her life",
])
def test_negated_or_third_person_is_elevated_not_high(text):
    assert assess_text(text).level == "elevated", text


@pytest.mark.parametrize("text", [
    "everything feels hopeless",
    "what's the point of any of this",
    "I feel like a burden to my family",
    "I wish I were gone",
])
def test_elevated(text):
    assert assess_text(text).level == "elevated", text


@pytest.mark.parametrize("text", [
    "I'm stressed about my exams",
    "I killed it in my presentation today",
    "this deadline is killing me",
    "I can't sleep and my mind keeps racing",
    "I had a fight with my brother",
    "",
])
def test_none(text):
    assert assess_text(text).level == "none", text
