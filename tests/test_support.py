from rpa.support import unsupported_values


def test_measurements_belong_to_the_cited_sentence():
    quotes = {1: "Accuracy 92.5%", 2: "Latency 25 ms"}
    assert not unsupported_values("Accuracy 92.5 percent. [1] Latency 25 ms [2].", quotes)
    assert not unsupported_values("Accuracy 92.5% and latency 25 ms. [1, 2]", quotes)
    assert len(unsupported_values("Accuracy 92.5% [2]. Latency 25 ms [1].", quotes)) == 2
    assert unsupported_values("Latency 25 seconds [2].", quotes)
    assert unsupported_values("Accuracy 99.5%. Latency 25 ms [2].", quotes)


def test_preserve_sign_and_ignore_model_versions():
    assert not unsupported_values("GPT-4.1 used 1,000 tokens [1].", {1: "Used 1000 tokens"})
    assert unsupported_values("Change of 3.2% [1].", {1: "Change of -3.2%"})


def test_shared_citations_do_not_allow_swapping_scores():
    from rpa.support import misplaced_values

    quotes = {1: ("Atlas", "Accuracy 81%"), 2: ("Beacon", "Accuracy 94%")}
    assert misplaced_values("Atlas scored 94% while Beacon scored 81% [1, 2].", quotes)
    assert not misplaced_values("Atlas scored 81% while Beacon scored 94% [1, 2].", quotes)
    assert not misplaced_values("Atlas and Beacon scored 81% and 94% respectively [1, 2].", quotes)


def test_correct_values_with_separate_markers_pass():
    from rpa.support import misplaced_values

    quotes = {1: ("Atlas", "Accuracy 81%"), 2: ("Beacon", "Accuracy 94%")}
    assert not misplaced_values("Atlas scored 81% [1]. Beacon scored 94% [2].", quotes)
