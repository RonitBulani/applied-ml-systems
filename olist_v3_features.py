"""Provisional Olist v3 seller/product enrichment at one-row-per-order grain.

Research only. Retrospective seller assignments, product attributes, cart data,
and delivery promises are NOT proven immutable at purchase time. Outcome fields
are used solely by the pre-existing label loader, never as predictors.
"""
import csv
import math
from collections import defaultdict
from pathlib import Path

from compare_olist_promise_features import load_cases as load_promise_cases
from train_olist_baseline import load_cases as load_original_cases

BASE_COUNT = 9  # four purchase/location, four cart, one promise
NEW_CATEGORICAL = ("seller_relation", "dominant_product_category")
NEW_NUMERIC = ("log1p_product_weight_g_total", "log1p_product_volume_cm3_total", "product_missing_fraction")
NEW_FEATURES = NEW_CATEGORICAL + NEW_NUMERIC


def keyed_csv(folder, filename, key, fields):
    path = Path(folder) / filename
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        missing = set(fields) | {key}
        missing -= set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{filename}: missing fields {sorted(missing)}")
        result = {}
        for row in reader:
            ident = row[key]
            if not ident or ident in result:
                raise ValueError(f"{filename}: duplicate/missing {key}")
            result[ident] = row
        return result


def nonnegative_or_missing(text):
    if text is None or not str(text).strip():
        return None
    try:
        value = float(text)
    except (TypeError, ValueError) as exc:
        raise ValueError("Invalid product numeric attribute") from exc
    if not math.isfinite(value) or value < 0:
        raise ValueError("Negative/nonfinite product numeric attribute")
    return value


def product_metrics(row):
    weight = nonnegative_or_missing(row["product_weight_g"])
    dimensions = [nonnegative_or_missing(row[k]) for k in
                  ("product_length_cm", "product_height_cm", "product_width_cm")]
    volume = None if any(d is None for d in dimensions) else math.prod(dimensions)
    return weight, volume


def choose_category(counts):
    if not counts:
        return "UNKNOWN"
    max_count = max(counts.values())
    return sorted(k for k, n in counts.items() if n == max_count)[0]


def assemble_order(items, products, sellers, customer_state):
    """Use items only, no post-purchase timestamps, and deterministic tie handling."""
    if not items:
        raise ValueError("Eligible order has no items")
    seller_states, category_counts = set(), defaultdict(int)
    total_weight = total_volume = 0.0
    missing_products = 0
    for item in items:
        product_id, seller_id = item["product_id"], item["seller_id"]
        if product_id not in products or seller_id not in sellers:
            raise ValueError("Item refers to an unknown seller/product")
        seller_state = (sellers[seller_id]["seller_state"] or "").strip().upper()
        seller_states.add(seller_state or "UNKNOWN")
        product = products[product_id]
        category = (product["product_category_name"] or "").strip() or "UNKNOWN"
        category_counts[category] += 1
        weight, volume = product_metrics(product)
        if weight is None or volume is None:
            missing_products += 1
        if weight is not None:
            total_weight += weight
        if volume is not None:
            total_volume += volume
    if len(seller_states) != 1:
        relation = "MULTIPLE_SELLER_STATES"
    elif "UNKNOWN" in seller_states:
        relation = "UNKNOWN"
    elif next(iter(seller_states)) == customer_state.strip().upper():
        relation = "SAME_STATE"
    else:
        relation = "DIFFERENT_STATE"
    return (relation, choose_category(category_counts),
            float(math.log1p(total_weight)), float(math.log1p(total_volume)),
            missing_products / len(items))


def read_items(folder):
    result = defaultdict(list)
    seen = set()
    path = Path(folder) / "olist_order_items_dataset.csv"
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not {"order_id", "order_item_id", "product_id", "seller_id"}.issubset(reader.fieldnames or []):
            raise ValueError("Order items missing required keys")
        for row in reader:
            order_id, item_id = row["order_id"], row["order_item_id"]
            if not order_id or not item_id or (order_id, item_id) in seen:
                raise ValueError("Duplicate/missing order-item key")
            seen.add((order_id, item_id))
            result[order_id].append(row)
    return result


def load_cases(folder):
    """Yield (purchase, delivered, feature_tuple, late) with v2 fold compatibility.

    The two existing loaders must agree on the eligible order identity sequence;
    check it explicitly instead of relying on an implicit positional join.
    """
    folder = Path(folder)
    original, eligibility = load_original_cases(folder)
    base, other_eligibility = load_promise_cases(folder)
    if eligibility != other_eligibility or len(original) != len(base):
        raise ValueError("Mismatch between established Olist case loaders")
    products = keyed_csv(folder, "olist_products_dataset.csv", "product_id", (
        "product_category_name", "product_weight_g", "product_length_cm",
        "product_height_cm", "product_width_cm"))
    sellers = keyed_csv(folder, "olist_sellers_dataset.csv", "seller_id", ("seller_state",))
    items = read_items(folder)
    enriched = []
    for (purchase, order_id, original_features, label), (p, delivered, features, late) in zip(original, base):
        if purchase != p or int(label) != int(late) or tuple(features[:4]) != tuple(original_features):
            raise ValueError("Positional order mismatch in established Olist loaders")
        if len(features) != BASE_COUNT:
            raise ValueError("Unexpected existing Olist feature schema")
        extra = assemble_order(items.get(order_id), products, sellers, original_features[0])
        enriched.append((purchase, delivered, tuple(features) + extra, int(late)))
    return enriched, eligibility
