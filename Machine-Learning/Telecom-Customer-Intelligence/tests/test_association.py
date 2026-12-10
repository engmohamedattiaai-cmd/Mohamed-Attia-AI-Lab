
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules


def test_apriori_frequent_itemsets():
    transactions = pd.DataFrame({
        "Internet": [1, 1, 0, 1, 1],
        "Voice":    [1, 1, 1, 0, 1],
        "SMS":      [0, 1, 1, 0, 1]
    }).astype(bool)

    itemsets = apriori(
        transactions,
        min_support=0.4,
        use_colnames=True
    )

    assert not itemsets.empty
    assert "support" in itemsets.columns
    assert "itemsets" in itemsets.columns


def test_support_values():
    transactions = pd.DataFrame({
        "Internet": [1, 1, 0, 1],
        "Voice": [1, 1, 1, 0]
    }).astype(bool)

    itemsets = apriori(
        transactions,
        min_support=0.25,
        use_colnames=True
    )

    assert itemsets["support"].between(0, 1).all()


def test_association_rules_generation():
    transactions = pd.DataFrame({
        "Internet": [1, 1, 0, 1, 1],
        "Voice": [1, 1, 1, 0, 1],
        "SMS": [0, 1, 1, 0, 1]
    }).astype(bool)

    itemsets = apriori(
        transactions,
        min_support=0.4,
        use_colnames=True
    )

    rules = association_rules(
        itemsets,
        metric="confidence",
        min_threshold=0.5
    )

    assert isinstance(rules, pd.DataFrame)
    assert "confidence" in rules.columns
    assert rules["confidence"].between(0, 1).all()


def test_rules_have_antecedents_and_consequents():
    transactions = pd.DataFrame({
        "Internet": [1, 1, 0, 1, 1],
        "Voice": [1, 1, 1, 0, 1],
        "SMS": [0, 1, 1, 0, 1]
    }).astype(bool)

    itemsets = apriori(
        transactions,
        min_support=0.4,
        use_colnames=True
    )

    rules = association_rules(
        itemsets,
        metric="confidence",
        min_threshold=0.5
    )

    assert "antecedents" in rules.columns
    assert "consequents" in rules.columns
