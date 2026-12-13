from harness.memory import ContextManager, MemoryStore, estimate_tokens, tokenize


def test_bm25_finds_gold_among_distractors():
    m = MemoryStore()
    for t in ["The cafeteria menu changes every Monday.", "The on-call engineer for project Quartz is Mira.",
              "The on-call engineer for project Falcon is Chen.", "The access code for the print lab is P318."]:
        m.add(t, tags=["fact"])
    top = m.search("Who is the on-call engineer for project Falcon?", k=1, tag="fact")
    assert top and "Falcon" in top[0][1]["text"]


def test_tag_filter_and_empty():
    m = MemoryStore()
    assert m.search("x") == []
    m.add("lesson", tags=["code_fix"])
    assert m.search("lesson", tag="file_qa") == []


def test_persistence_roundtrip(tmp_path):
    p = tmp_path / "m.jsonl"
    MemoryStore(p).add("remember the milk", tags=["fact"])
    assert len(MemoryStore(p).items) == 1


def test_cjk_tokenizer():
    assert "测试" in tokenize("这是测试")


def test_compaction_shrinks_old_tool_output_but_keeps_recent_and_structure():
    big = "x" * 4000
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "task"}]
    for i in range(6):
        msgs += [{"role": "assistant", "content": None, "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
                 {"role": "tool", "tool_call_id": f"c{i}", "content": big}]
    cm = ContextManager(budget_tokens=3000, keep_last=4)
    out, stat = cm.compact(msgs)
    assert stat["compacted"] and stat["after"] < stat["before"]
    assert len(out) == len(msgs)
    assert out[-1]["content"] == big and "compacted" in out[3]["content"]
    assert estimate_tokens(big) > 1000
