"""Provisional ZIP-prefix geographic enrichment for Olist v3 modelling.

One row per eligible delivered order; no target in geographic transformations.
Coordinates are retrospective proxies, NOT confirmed checkout-time snapshots.
"""
import math
from collections import defaultdict
from pathlib import Path

from audit_olist_geospatial_feasibility_v3 import (
    brazil_bounds, haversine_km, load_locations, load_unique, rows, valid_coord, zip_prefix,
)
from olist_v3_features import load_cases as load_v3_cases, read_items
from train_olist_baseline import load_cases as load_original_cases

GEO_NAMES = ("log1p_max_distance_km", "missing_geo", "unreliable_geo", "distance_per_promise_day")
GEO_FIRST_COLUMN = 14  # existing four base + four cart + one promise + five v3 fields
SPREAD_THRESHOLD_KM = 50.0  # audit-first sensitivity flag, not an inferred accuracy guarantee


def quality_prefixes(folder, centers, state_votes, threshold=SPREAD_THRESHOLD_KM):
    """Flag prefixes with >threshold max deviation or inconsistent state labels.

    Reuses audit's median centroids, scans raw coordinates again to avoid caching
    all points twice, and never uses delivery labels.
    """
    flagged = {prefix for prefix, votes in state_votes.items() if len(votes) > 1}
    for row in rows(folder, "olist_geolocation_dataset.csv"):
        prefix = zip_prefix(row["geolocation_zip_code_prefix"])
        if prefix not in centers:
            continue
        coord = valid_coord(row["geolocation_lat"], row["geolocation_lng"])
        if coord is None or not brazil_bounds(coord):
            continue
        if haversine_km(centers[prefix], coord) > threshold:
            flagged.add(prefix)
    return flagged


def geographic_values(customer, seller_ids, sellers, centers, state_votes, flagged, promised_days):
    """Return four numeric features; preserve orders with missing geography.

    Max distance across distinct sellers approximates multi-seller route extent.
    It is NOT road distance and does not account for shipping/carrier networks.
    """
    customer_prefix = zip_prefix(customer["customer_zip_code_prefix"])
    customer_state = (customer.get("customer_state") or "").strip().upper()
    unreliable = customer_prefix in flagged
    if customer_prefix in centers and state_votes.get(customer_prefix):
        unreliable |= customer_state not in state_votes[customer_prefix]
    missing = customer_prefix not in centers or not seller_ids
    distances = []
    for seller_id in sorted(set(seller_ids)):
        if seller_id not in sellers:
            raise ValueError("Order references an unknown seller")
        seller = sellers[seller_id]
        prefix = zip_prefix(seller["seller_zip_code_prefix"])
        unreliable |= prefix in flagged
        state = (seller.get("seller_state") or "").strip().upper()
        if prefix in centers and state_votes.get(prefix):
            unreliable |= state not in state_votes[prefix]
        if prefix not in centers:
            missing = True
            continue
        if customer_prefix in centers:
            distances.append(haversine_km(centers[customer_prefix], centers[prefix]))
    if missing or not distances:
        return (math.nan, 1.0, float(bool(unreliable)), math.nan)
    distance = max(distances)
    promise = float(promised_days)
    if not math.isfinite(promise) or promise < 0:
        raise ValueError("Invalid promised days")
    return (math.log1p(distance), 0.0, float(bool(unreliable)),
            math.log1p(distance) / max(1.0, promise))


def load_geo_cases(folder):
    """Order identity alignment checked, all eligible observations retained."""
    folder = Path(folder)
    original, original_eligibility = load_original_cases(folder)
    base, eligibility = load_v3_cases(folder)
    if len(base) != len(original) or eligibility != original_eligibility:
        raise ValueError("Olist loader mismatch")
    centers, votes, _, _, _ = load_locations(folder)
    flagged = quality_prefixes(folder, centers, votes)
    customers = load_unique(folder, "olist_customers_dataset.csv", "customer_id")
    sellers = load_unique(folder, "olist_sellers_dataset.csv", "seller_id")
    orders = load_unique(folder, "olist_orders_dataset.csv", "order_id")
    items = read_items(folder)
    result = []
    coverage = {"complete": 0, "missing": 0, "unreliable_complete": 0}
    for old, case in zip(original, base):
        purchase, order_id, source_features, old_late = old
        new_purchase, delivered, features, late = case
        if purchase != new_purchase or int(old_late) != int(late) or tuple(features[:4]) != tuple(source_features):
            raise ValueError("Olist case alignment failed")
        if len(features) != GEO_FIRST_COLUMN:
            raise ValueError("Unexpected v3 feature count")
        order = orders[order_id]
        customer = customers[order["customer_id"]]
        seller_ids = [r["seller_id"] for r in items.get(order_id, [])]
        geo = geographic_values(customer, seller_ids, sellers, centers, votes, flagged, features[8])
        coverage["missing" if geo[1] else "complete"] += 1
        if geo[2] and not geo[1]:
            coverage["unreliable_complete"] += 1
        result.append((purchase, delivered, tuple(features) + geo, int(late)))
    return result, eligibility, coverage
