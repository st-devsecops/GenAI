"""Seed data scenarios + Module 2 customer models."""

import pytest

from resolveai.ml.models import churn_probability, loyalty_tier, train
from resolveai.store.seed import seed_database


@pytest.fixture(scope="module")
def trained_dir(tmp_path_factory):
    """Always YOUR train() - these tests grade story RES-101."""
    d = tmp_path_factory.mktemp("trained")
    report = train(d)
    assert report["churn_auc"] > 0.8, report
    return d


def test_seed_is_deterministic_and_idempotent(store, settings):
    assert store.count("customers") == 125 and store.count("orders") > 300
    assert seed_database(store, settings.today)["seeded"] is False


def test_scenario_orders_exist(store):
    for oid in [f"ORD-{n}" for n in range(50001, 50011)]:
        assert store.get_order(oid), oid


def test_churn_model_ranks_scenarios(store, settings, trained_dir):
    risky = churn_probability(store.get_customer("CUST-1003"), trained_dir)
    loyal = churn_probability(store.get_customer("CUST-1001"), trained_dir)
    assert risky >= settings.churn_risk_threshold > loyal


def test_rfm_segmentation_tiers(store, trained_dir):
    assert loyalty_tier(store.get_customer("CUST-1004"), trained_dir) == "Platinum"  # frequent, recent, high spend
    assert loyalty_tier(store.get_customer("CUST-1003"), trained_dir) == "Bronze"  # low spend, lapsed


def test_lapsed_big_spender_is_not_platinum(trained_dir):
    lapsed = {"total_spend": 160000, "orders_90d": 1, "days_since_last_order": 140}
    assert loyalty_tier(lapsed, trained_dir) != "Platinum"
