# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Tests for deterministic argument matching."""

import pytest

from slate.matching import arguments_match, is_free_text, parse_tool_call, values_match


class TestIdentifiers:
    def test_case_and_whitespace_insensitive(self):
        assert values_match(" oc-2023-blk ", "OC-2023-BLK")

    def test_different_identifier_rejected(self):
        assert not values_match("OC-2023-BLU", "OC-2023-BLK")

    def test_prefix_of_identifier_rejected(self):
        assert not values_match("OC-2023", "OC-2023-BLK")


class TestNumbers:
    def test_int_float_equivalent(self):
        assert values_match(35, 35.0)

    def test_numeric_string_with_currency(self):
        assert values_match("$29.99", 29.99)
        assert values_match(29.99, "$29.99")

    def test_cent_difference_rejected(self):
        assert not values_match(49.99, 50.0)

    def test_bool_is_not_a_number(self):
        assert not values_match(True, 1)


class TestBooleans:
    def test_string_booleans(self):
        assert values_match("true", True)
        assert not values_match("false", True)


class TestDates:
    @pytest.mark.parametrize("value", ["2023-09-15", "September 15, 2023", "Sep 15, 2023", "09/15/2023", "15 September 2023"])
    def test_formats_equivalent(self, value):
        assert values_match(value, "2023-09-15")
        assert values_match(value, "September 15, 2023")

    def test_different_day_rejected(self):
        assert not values_match("2023-09-16", "2023-09-15")

    def test_time_optional_on_one_side(self):
        assert values_match("2024-06-01", "2024-06-01T10:00:00Z")
        assert not values_match("2024-06-01T11:00:00Z", "2024-06-01T10:00:00Z")


class TestStrings:
    def test_phrase_containment(self):
        assert values_match("Bose QuietComfort Ultra Headphones - Black", "Bose QuietComfort Ultra Headphones")

    def test_unrelated_phrase_rejected(self):
        assert not values_match("Sony WH-1000XM5", "Bose QuietComfort Ultra Headphones")

    def test_free_text_accepts_any_non_empty_text(self):
        gold = "Dear customer, thank you for reaching out. Your refund has been processed."
        assert is_free_text(gold)
        assert values_match("Hello! Your refund is done.", gold)
        assert not values_match("  ", gold)

    def test_product_name_is_not_free_text(self):
        assert not is_free_text("Ninja DualBrew Pro Specialty Coffee System")


class TestContainers:
    def test_list_order_insensitive(self):
        assert values_match(["b", "a"], ["a", "b"])

    def test_list_length_must_match(self):
        assert not values_match(["a"], ["a", "b"])

    def test_scalar_for_single_element_list(self):
        assert values_match("WS-1", ["WS-1"])

    def test_dict_requires_every_gold_key(self):
        assert values_match({"length": 20, "width": 14, "extra": 1}, {"length": 20, "width": 14})
        assert not values_match({"length": 20}, {"length": 20, "width": 14})


class TestArgumentsMatch:
    def test_extra_agent_arguments_ignored(self):
        assert arguments_match({"sku": "A1", "note": "x"}, {"sku": "A1"})

    def test_missing_argument_rejected(self):
        assert not arguments_match({"sku": "A1"}, {"sku": "A1", "quantity": 2})

    def test_empty_gold_argument_may_be_omitted(self):
        assert arguments_match({"sku": "A1"}, {"sku": "A1", "notes": None})


class TestParseToolCall:
    def test_literal_call(self):
        assert parse_tool_call("f(a='x, y', b=[1, 2], c=true)") == ("f", {"a": "x, y", "b": [1, 2], "c": True})

    def test_not_a_call(self):
        assert parse_tool_call("hello") == (None, {})
