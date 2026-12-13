"""Read-only feasibility audit of Olist purchase-time snapshots and censoring.

Source CSVs contain retrospective status/attributes, not historical event history.
Do not equate final non-delivery states with right censoring, and do not use this
report for model selection or outcomes in previously examined holdouts.
"""
import argparse
import csv
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

from audit_olist import parse_date

ORDERS = {'order_id', 'order_status', 'order_purchase_timestamp', 'order_approved_at',
          'order_delivered_carrier_date', 'order_delivered_customer_date',
          'order_estimated_delivery_date'}
ITEMS = {'order_id', 'order_item_id', 'shipping_limit_date'}


def read_table(folder, filename, columns):
    with (Path(folder) / filename).open(newline='', encoding='utf-8-sig') as source:
        reader = csv.DictReader(source)
        missing = columns - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f'{filename}: missing fields {sorted(missing)}')
        yield from reader


def timing(value, purchase):
    """Classify timestamp relation to purchase without treating it as immutable."""
    if not (value or '').strip():
        return 'missing'
    event = parse_date(value)
    if event is None:
        return 'invalid'
    if purchase is None:
        return 'purchase_invalid'
    return 'before_purchase' if event < purchase else 'at_purchase' if event == purchase else 'after_purchase'


def audit(folder):
    orders = {}
    statuses = Counter()
    timing_by_field = {field: Counter() for field in
                       ('order_approved_at', 'order_delivered_carrier_date',
                        'order_delivered_customer_date', 'order_estimated_delivery_date')}
    # Using only development purchase months protects previously inspected later months
    # from additional detailed outcome stratification or exploratory model selection.
    development_statuses = Counter()
    for row in read_table(folder, 'olist_orders_dataset.csv', ORDERS):
        ident = row['order_id']
        if not ident or ident in orders:
            raise ValueError('Duplicate/missing order_id')
        purchase = parse_date(row['order_purchase_timestamp'])
        status = (row['order_status'] or '').strip().lower() or 'unknown'
        orders[ident] = purchase
        statuses[status] += 1
        if purchase is not None and purchase < datetime(2018, 6, 1):
            development_statuses[status] += 1
        for field, counts in timing_by_field.items():
            counts[timing(row[field], purchase)] += 1
    if not orders:
        raise ValueError('Empty orders table')
    shipping = Counter()
    unknown_order = 0
    item_count = 0
    duplicate_items = 0
    seen_items = set()
    for row in read_table(folder, 'olist_order_items_dataset.csv', ITEMS):
        item_count += 1
        key = (row['order_id'], row['order_item_id'])
        if not key[0] or not key[1] or key in seen_items:
            duplicate_items += 1
        seen_items.add(key)
        if row['order_id'] not in orders:
            unknown_order += 1
        shipping[timing(row['shipping_limit_date'], orders.get(row['order_id']))] += 1
    return {
        'status': 'OLIST_V3_SNAPSHOT_PROVENANCE_FEASIBILITY',
        'scope': 'Read-only aggregate timing/semantics audit; does not reconstruct snapshots',
        'orders_total': len(orders),
        'archived_final_status_counts': dict(sorted(statuses.items())),
        'development_before_2018_june_final_status_counts': dict(sorted(development_statuses.items())),
        'source_timestamp_relations_to_purchase': {k: dict(sorted(v.items())) for k, v in timing_by_field.items()},
        'items_total': item_count,
        'shipping_limit_relation_to_purchase_item_rows': dict(sorted(shipping.items())),
        'items_unknown_order': unknown_order,
        'duplicate_or_missing_item_keys': duplicate_items,
        'historical_snapshot_feasibility': {
            'verified_archive_extraction_timestamp': None,
            'verified_order_status_event_history': False,
            'verified_order_item_or_seller_assignment_history': False,
            'verified_promise_creation_or_revision_history': False,
            'identifiable_historical_orders_in_transit_at_arbitrary_cutoff': False,
            'defensible_all_order_censoring_cutoff': None,
            'conclusion': 'Cannot reconstruct point-in-time order states or defensible all-order survival censoring from these CSVs alone.'
        },
        'feature_provenance_decisions': {
            'purchase_timestamp': 'candidate_purchase_time_input',
            'customer_state_and_zip': 'provisional_no_customer_attribute_history',
            'order_item_count_price_freight': 'provisional_no_cart_or_charge_snapshot',
            'product_attributes': 'provisional_no_product_catalog_history',
            'seller_assignment_state_geo_distance': 'provisional_no_assignment_or_location_history',
            'estimated_delivery_date': 'provisional_no_timestamped_promise_or_revision_history',
            'order_approved_at': 'exclude_can_follow_purchase',
            'shipping_limit_date': 'exclude_not_proven_available_at_purchase',
            'carrier_delivery_and_customer_delivery_timestamps': 'outcomes_only_exclude_from_features',
            'final_order_status': 'retrospective_state_not_purchase_time_feature',
        },
        'limitations': [
            'Archive final statuses are not snapshots at each historical prediction date.',
            'Timestamp relative to purchase establishes event ordering, not field creation or immutable availability.',
            'Shipping-limit-date diagnostics are counted per item, not per order.',
            'No defensible observation end or event-history semantics; do not label non-delivered states as censored.',
            'Previously explored June-August 2018 outcome months are not stratified or evaluated by this audit.',
            'No model fitting, MLflow writes, artifacts, or deployment decisions.',
        ],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=Path('local_data/olist_raw'))
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args()
    try:
        if a.output.exists():
            raise ValueError('Refusing to overwrite existing report')
        report = audit(a.data_dir)
        a.output.parent.mkdir(parents=True, exist_ok=True)
        with a.output.open('x', encoding='utf-8') as target:
            json.dump(report, target, indent=2)
            target.write('\n')
        print(json.dumps({'status': report['status'],
                          'orders_total': report['orders_total'],
                          'archived_final_status_counts': report['archived_final_status_counts'],
                          'source_timestamp_relations_to_purchase': report['source_timestamp_relations_to_purchase'],
                          'shipping_limit_relation_to_purchase_item_rows': report['shipping_limit_relation_to_purchase_item_rows'],
                          'historical_snapshot_feasibility': report['historical_snapshot_feasibility'],
                          'output': str(a.output)}, indent=2))
    except (ValueError, OSError, KeyError, TypeError, csv.Error) as exc:
        p.exit(1, f'Olist snapshot audit refused: {exc}\n')

if __name__ == '__main__':
    main()
