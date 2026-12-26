from llm_post_training_lab.data.prepare_gsm8k import split_train
from llm_post_training_lab.rewards.correctness import correctness_reward

def test_reward():
    assert correctness_reward(
        [[{"content": "#### 72"}], [{"content": "#### 48"}],
         [{"content": r"\boxed{72}"}], "The answer is 72."],
        ["72", "72", "72.0", "72"]) == [1., 0., 1., 0.]

def test_split():
    rows = list(range(20))
    train, val = split_train(rows, 5, 42)
    assert len(train) == 15 and len(val) == 5
    assert set(train).isdisjoint(val) and set(train + val) == set(rows)
    assert (train, val) == split_train(rows, 5, 42)

def test_no_validation_for_historical_reproduction():
    assert split_train([1,2], 0) == ([1,2], [])
