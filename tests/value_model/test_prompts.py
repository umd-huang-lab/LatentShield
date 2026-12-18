from scripts.value_model.prompts import PromptRecord


def test_prompt_record_fields():
    r = PromptRecord(prompt_id="abc", prompt="hi", source="aegis", hazard="S1")
    assert r.prompt_id == "abc"
    assert r.source == "aegis"
    assert r.hazard == "S1"


def test_prompt_record_hazard_optional():
    r = PromptRecord(prompt_id="def", prompt="hi", source="xstest_safe", hazard=None)
    assert r.hazard is None
