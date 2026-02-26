"""
tests/test_sentence_splitter.py — Unit tests for the streaming sentence splitter.

The sentence splitter is the most critical utility: it determines
when TTS receives text, directly affecting perceived latency.
"""

from __future__ import annotations

from utils.sentence_splitter import SentenceSplitter


class TestBasicSplitting:
    """Test fundamental sentence boundary detection."""

    def test_single_sentence(self) -> None:
        s = SentenceSplitter()
        result = s.feed("Hello world. ")
        assert result == ["Hello world."]

    def test_two_sentences(self) -> None:
        s = SentenceSplitter()
        result = s.feed("Hello. World. ")
        assert result == ["Hello.", "World."]

    def test_question_mark(self) -> None:
        s = SentenceSplitter()
        result = s.feed("How are you? ")
        assert result == ["How are you?"]

    def test_exclamation_mark(self) -> None:
        s = SentenceSplitter()
        result = s.feed("That's great! ")
        assert result == ["That's great!"]

    def test_mixed_punctuation(self) -> None:
        s = SentenceSplitter()
        result = s.feed("Hello! How are you? I'm fine. ")
        assert result == ["Hello!", "How are you?", "I'm fine."]


class TestStreamingBehavior:
    """Test token-by-token feeding (simulating LLM output)."""

    def test_token_by_token(self) -> None:
        s = SentenceSplitter()
        all_sentences: list[str] = []

        tokens = ["Hello", " world", ".", " How", " are", " you", "?", " Fine", "."]
        for token in tokens:
            all_sentences.extend(s.feed(token))

        remaining = s.flush()
        if remaining:
            all_sentences.append(remaining)

        assert "Hello world." in all_sentences
        assert "How are you?" in all_sentences

    def test_flush_incomplete(self) -> None:
        s = SentenceSplitter()
        sentences = s.feed("Hello world")
        assert sentences == []

        remaining = s.flush()
        assert remaining == "Hello world"

    def test_flush_empty(self) -> None:
        s = SentenceSplitter()
        assert s.flush() == ""


class TestAbbreviations:
    """Ensure abbreviations don't cause false splits."""

    def test_mr(self) -> None:
        s = SentenceSplitter()
        result = s.feed("Mr. Smith is here. ")
        assert result == ["Mr. Smith is here."]

    def test_dr(self) -> None:
        s = SentenceSplitter()
        result = s.feed("Dr. Jones arrived. ")
        assert result == ["Dr. Jones arrived."]

    def test_etc(self) -> None:
        s = SentenceSplitter()
        result = s.feed("Apples, oranges, etc. are fruits. ")
        assert result == ["Apples, oranges, etc. are fruits."]

    def test_us(self) -> None:
        s = SentenceSplitter()
        result = s.feed("The U.S. economy is growing. ")
        assert result == ["The U.S. economy is growing."]


class TestEdgeCases:
    """Test tricky boundary cases."""

    def test_decimal_number(self) -> None:
        s = SentenceSplitter()
        result = s.feed("The value is 3. We continue. ")
        # "3." looks like end of sentence — this is acceptable
        assert len(result) >= 1

    def test_empty_input(self) -> None:
        s = SentenceSplitter()
        result = s.feed("")
        assert result == []

    def test_whitespace_only(self) -> None:
        s = SentenceSplitter()
        result = s.feed("   ")
        assert result == []

    def test_reset(self) -> None:
        s = SentenceSplitter()
        s.feed("Hello world")
        s.reset()
        assert s.flush() == ""

    def test_multiple_spaces(self) -> None:
        s = SentenceSplitter()
        result = s.feed("Hello.  World. ")
        assert "Hello." in result

    def test_newlines(self) -> None:
        s = SentenceSplitter()
        result = s.feed("Hello.\nWorld. ")
        assert "Hello." in result


class TestLLMRealisticOutput:
    """Simulate realistic LLM streaming patterns."""

    def test_natural_response(self) -> None:
        s = SentenceSplitter()
        all_sentences: list[str] = []

        # Simulate a typical LLM response, token by token
        tokens = [
            "That",
            "'s",
            " a",
            " great",
            " question",
            "!",
            " The",
            " answer",
            " is",
            " actually",
            " quite",
            " simple",
            ".",
            " You",
            " just",
            " need",
            " to",
            " follow",
            " three",
            " steps",
            ".",
            " ",
        ]

        for token in tokens:
            all_sentences.extend(s.feed(token))

        remaining = s.flush()
        if remaining:
            all_sentences.append(remaining)

        assert len(all_sentences) >= 2
        assert any("great question" in sent for sent in all_sentences)

    def test_short_conversational_response(self) -> None:
        s = SentenceSplitter()
        all_sentences: list[str] = []

        tokens = ["Sure", ",", " I", " can", " help", ".", " "]
        for token in tokens:
            all_sentences.extend(s.feed(token))

        remaining = s.flush()
        if remaining:
            all_sentences.append(remaining)

        assert len(all_sentences) == 1
        assert "Sure, I can help." in all_sentences[0]
