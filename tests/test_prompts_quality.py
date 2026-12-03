from gpubench import prompts, quality


def test_prompts_are_deterministic_and_distinct():
    for label, chars in prompts.PASSAGE_CHARS.items():
        users = [prompts.messages(label, i)[1]["content"] for i in range(prompts.POOL)]
        assert len(set(users)) == prompts.POOL
        assert users[5] == prompts.messages(label, 5)[1]["content"]
        assert all(chars * 0.97 < len(u) - len(prompts.INSTRUCTION) - 35 <= chars + 5 for u in users)
        # No two prompts start with the same text, so nothing can be shared through a prefix cache.
        assert len({u[:120] for u in users}) == prompts.POOL


def test_manifest_is_stable():
    assert prompts.manifest() == prompts.manifest()
    assert set(prompts.manifest()) == {"short", "medium", "long"}


def test_question_set():
    qs = quality.load_questions()
    assert len(qs) == 450
    assert {q["tier"] for q in qs} == {"easy", "medium", "hard"}
    assert all(len(q["choices"]) == 4 and q["answer"] in "ABCD" for q in qs)
    assert len(quality.load_questions(60)) == 60
    text = quality.to_messages(qs[0])[1]["content"]
    assert "\nA. " in text and "\nD. " in text


def test_parse_answer():
    assert quality.parse_answer("B") == ("B", "strict")
    assert quality.parse_answer(" C. ribosomes") == ("C", "strict")
    assert quality.parse_answer("(D)") == ("D", "strict")
    assert quality.parse_answer("The answer is A.") == ("A", "lenient")
    assert quality.parse_answer("Answer: B") == ("B", "lenient")
    assert quality.parse_answer("Both") == (None, "invalid")
    assert quality.parse_answer("") == (None, "invalid")
    assert quality.parse_answer(None) == (None, "invalid")
