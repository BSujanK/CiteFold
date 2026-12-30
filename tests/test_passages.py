from rpa.passages import aspects

CATALOG = [("a", "Atlas", "Atlas Method"), ("b", "Beacon", "Beacon Method")]


def test_separate_scopes_and_shared_predicate():
    parts = aspects("What is the cost of Atlas? How accurate is Beacon?", CATALOG)
    assert [keys for keys, _ in parts] == [["a"], ["b"]]
    assert "cost" in parts[0][1] and "accurate" in parts[1][1]
    shared = aspects("How do Atlas and Beacon store conversations?", CATALOG)
    assert len(shared) == 1 and shared[0][0] == ["a", "b"]


def test_inherit_scope_for_follow_up():
    parts = aspects("How does Atlas store messages and when does it delete them?", CATALOG)
    assert [keys for keys, _ in parts] == [["a"], ["a"]]


def test_second_sentence_keeps_the_paper_scope():
    parts = aspects("Explain storage in Atlas. What are the limitations?", CATALOG)
    assert [keys for keys, _ in parts] == [["a"], ["a"]]
    assert "storage" in parts[0][1] and "limitations" in parts[1][1]


def test_benchmark_is_topic_and_acronym_expands():
    from rpa.passages import parse_query

    catalog = [*CATALOG, ("c", "TiM", "Think-in-Memory: Long Term Memory")]
    keys, topic, _ = parse_query("Compare Atlas and Beacon results on TiM", catalog)
    assert keys == ["a", "b"] and "TiM" in topic
    assert parse_query("How does Think-in-Memory work?", catalog)[0] == ["c"]
    assert parse_query("Compare Atlas versus TiM", catalog)[0] == ["a", "c"]


def test_secondary_method_inside_topic_list():
    parts = aspects("In Atlas, explain cost, Beacon, timing, errors.", CATALOG)
    assert parts[0][0] == ["a"]
    assert "Beacon" in parts[0][1]


def test_named_comparison_covers_each_dimension_for_both_subjects():
    assert aspects("Compare Atlas and Beacon on accuracy, recall, and inference cost.", CATALOG) == [
        (["a", "b"], "accuracy"),
        (["a", "b"], "recall"),
        (["a", "b"], "inference cost"),
    ]
    assert aspects("Compare Atlas on accuracy with Beacon on latency", CATALOG) != [
        (["a", "b"], "accuracy"),
        (["a", "b"], "latency"),
    ]
