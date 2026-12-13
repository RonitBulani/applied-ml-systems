"""Read-only Olist geospatial and model-target feasibility audit.

No training, no MLflow writes. Coordinates are approximate ZIP-prefix centroids,
not actual addresses or observed travel routes. All status/outcome fields are
used for descriptive audit only; not candidate purchase-time predictors.
"""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from audit_olist import classify_delivery, parse_date

FILES = {
    'olist_geolocation_dataset.csv': ('geolocation_zip_code_prefix','geolocation_lat','geolocation_lng','geolocation_state'),
    'olist_customers_dataset.csv': ('customer_id','customer_zip_code_prefix','customer_state'),
    'olist_sellers_dataset.csv': ('seller_id','seller_zip_code_prefix','seller_state'),
    'olist_orders_dataset.csv': ('order_id','customer_id','order_status','order_purchase_timestamp','order_delivered_customer_date','order_estimated_delivery_date'),
    'olist_order_items_dataset.csv': ('order_id','order_item_id','seller_id'),
}
BRAZIL_BOUNDS = (-35.0, 6.0, -75.0, -30.0)  # coarse diagnostic bounds; not authoritative borders
DISTANCE_BINS = (0, 100, 300, 700, 1500, 3000, float('inf'))


def rows(folder, name):
    with (Path(folder)/name).open(newline='', encoding='utf-8-sig') as stream:
        reader = csv.DictReader(stream)
        missing = set(FILES[name]) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f'{name} missing required fields: {sorted(missing)}')
        yield from reader


def zip_prefix(value):
    value = str(value or '').strip()
    if not value or not value.isdecimal() or len(value) > 5:
        return None
    return value.zfill(5)


def valid_coord(lat, lon):
    try:
        la, lo = float(lat), float(lon)
    except (ValueError, TypeError):
        return None
    if not (math.isfinite(la) and math.isfinite(lo) and -90 <= la <= 90 and -180 <= lo <= 180):
        return None
    return la, lo


def brazil_bounds(coord):
    la, lo = coord
    a,b,c,d = BRAZIL_BOUNDS
    return a <= la <= b and c <= lo <= d


def haversine_km(a, b):
    lat1, lon1 = (math.radians(v) for v in a)
    lat2, lon2 = (math.radians(v) for v in b)
    dlat, dlon = lat2-lat1, lon2-lon1
    term = math.sin(dlat/2)**2 + math.cos(lat1)*math.cos(lat2)*math.sin(dlon/2)**2
    return 6371.0088 * 2 * math.asin(math.sqrt(min(1., max(0.,term))))


def load_locations(folder):
    points, states = defaultdict(list), defaultdict(Counter)
    quality = Counter()
    for row in rows(folder, 'olist_geolocation_dataset.csv'):
        quality['rows'] += 1
        prefix = zip_prefix(row['geolocation_zip_code_prefix'])
        if prefix is None:
            quality['bad_prefix'] += 1
            continue
        coord = valid_coord(row['geolocation_lat'], row['geolocation_lng'])
        if coord is None:
            quality['bad_coordinate'] += 1
            continue
        if not brazil_bounds(coord):
            quality['outside_coarse_brazil_bounds'] += 1
            continue
        points[prefix].append(coord)
        state = row['geolocation_state'].strip().upper()
        if state:
            states[prefix][state] += 1
    centers, prefix_quality = {}, Counter()
    spreads = []
    for prefix, coords in points.items():
        lat = median(p[0] for p in coords)
        lon = median(p[1] for p in coords)
        center = (lat,lon)
        centers[prefix] = center
        if len(coords) > 1:
            prefix_quality['multiple_geolocation_rows'] += 1
        if len(states[prefix]) > 1:
            prefix_quality['multiple_geolocation_states'] += 1
        if len(coords) > 1:
            deviations = [haversine_km(center, p) for p in coords]
            spread = max(deviations)
            spreads.append(spread)
            if spread > 50:
                prefix_quality['prefix_spread_over_50km'] += 1
            if spread > 200:
                prefix_quality['prefix_spread_over_200km'] += 1
    return centers, states, quality, prefix_quality, spreads


def load_unique(folder, name, key):
    result = {}
    for row in rows(folder,name):
        ident = row[key].strip()
        if not ident or ident in result:
            raise ValueError(f'{name}: duplicate or missing {key}')
        result[ident] = row
    return result


def dist_bin(value):
    if value < 100: return '0-100 km'
    if value < 300: return '100-300 km'
    if value < 700: return '300-700 km'
    if value < 1500: return '700-1500 km'
    if value < 3000: return '1500-3000 km'
    return '3000+ km'


def safe_quantiles(values):
    if not values:
        return {'n': 0, 'median': None, 'p90': None, 'p99': None, 'max': None}
    s = sorted(values)
    def q(f): return round(s[min(len(s)-1, int(math.ceil(f*len(s)))-1)], 2)
    return {'n':len(s),'median':q(.5),'p90':q(.9),'p99':q(.99),'max':round(s[-1],2)}


def audit(folder):
    centers, prefix_states, geo_quality, prefix_quality, spreads = load_locations(folder)
    customers = load_unique(folder,'olist_customers_dataset.csv','customer_id')
    sellers = load_unique(folder,'olist_sellers_dataset.csv','seller_id')
    orders = load_unique(folder,'olist_orders_dataset.csv','order_id')
    items = defaultdict(list)
    keys = set()
    for row in rows(folder,'olist_order_items_dataset.csv'):
        pair = (row['order_id'], row['order_item_id'])
        if not pair[0] or not pair[1] or pair in keys:
            raise ValueError('Duplicate or missing order item key')
        keys.add(pair)
        items[pair[0]].append(row['seller_id'])
    quality = Counter()
    for label, entities, prefix_field, state_field in (
        ('customer', customers,'customer_zip_code_prefix','customer_state'),
        ('seller', sellers,'seller_zip_code_prefix','seller_state')):
        for row in entities.values():
            quality[f'{label}_rows'] += 1
            prefix = zip_prefix(row[prefix_field])
            if prefix is None:
                quality[f'{label}_invalid_zip'] += 1
            elif prefix not in centers:
                quality[f'{label}_zip_without_valid_geo'] += 1
            elif prefix_states[prefix] and row[state_field].strip().upper() not in prefix_states[prefix]:
                quality[f'{label}_state_disagrees_with_geo'] += 1
    eligible, eligibility = 0, Counter()
    order_quality = Counter()
    distance_summary, distance_bands = [], Counter()
    distinct_seller_count = Counter()
    late_by_distance = defaultdict(lambda: [0,0])
    known_duration_days = []
    for order in orders.values():
        reason, late = classify_delivery(order)
        eligibility[reason] += 1
        if reason != 'eligible':
            continue
        eligible += 1
        customer = customers.get(order['customer_id'])
        if customer is None:
            raise ValueError('Eligible order references missing customer')
        sellers_for_order = items.get(order['order_id'],[])
        if not sellers_for_order:
            order_quality['eligible_without_items'] += 1
            continue
        customer_prefix = zip_prefix(customer['customer_zip_code_prefix'])
        if customer_prefix not in centers:
            order_quality['eligible_customer_no_valid_geo'] += 1
            continue
        origin_points = []
        for seller_id in sorted(set(sellers_for_order)):
            seller = sellers.get(seller_id)
            if seller is None:
                raise ValueError('Eligible item references missing seller')
            prefix = zip_prefix(seller['seller_zip_code_prefix'])
            if prefix not in centers:
                order_quality['eligible_missing_one_or_more_seller_geo'] += 1
                origin_points=[]
                break
            origin_points.append(centers[prefix])
        if not origin_points:
            continue
        n_sellers = len(origin_points)
        distinct_seller_count[str(n_sellers) if n_sellers <= 3 else '4+'] += 1
        distances=[haversine_km(centers[customer_prefix], loc) for loc in origin_points]
        max_distance = max(distances)
        min_distance = min(distances)
        order_quality['eligible_with_complete_geo'] += 1
        if n_sellers > 1:
            order_quality['eligible_multi_seller_complete_geo'] += 1
        if max_distance > 3000:
            order_quality['max_distance_over_3000km'] += 1
        if min_distance < 1:
            order_quality['min_distance_under_1km'] += 1
        distance_summary.append(max_distance)
        band=dist_bin(max_distance)
        distance_bands[band] += 1
        # Restrict all label-stratified exploration to the established development period.
        purchase = parse_date(order['order_purchase_timestamp'])
        if purchase is not None and '2017-09' <= purchase.strftime('%Y-%m') <= '2018-05':
            late_by_distance[band][0] += 1
            late_by_distance[band][1] += int(late)
        delivery = parse_date(order['order_delivered_customer_date'])
        if purchase is not None and delivery is not None:
            known_duration_days.append((delivery-purchase).total_seconds()/86400)
    return {
        'status':'OLIST_GEOSPATIAL_MODEL_FEASIBILITY_AUDIT',
        'scope':'Aggregates only, no model training and no individual order/customer/seller details in output',
        'dataset':{'orders':len(orders),'customers':len(customers),'sellers':len(sellers),
                   'geolocation_rows':geo_quality['rows'],'valid_geolocation_prefixes':len(centers),
                   'eligible_delivered_orders':eligible},
        'geolocation_quality': dict(sorted(geo_quality.items())),
        'geolocation_prefix_quality':{**dict(sorted(prefix_quality.items())), 'max_deviation_from_median_km':safe_quantiles(spreads)},
        'entity_geolocation_coverage':dict(sorted(quality.items())),
        'eligible_order_geolocation_coverage':dict(sorted(order_quality.items())),
        'distance_proxy':{'definition':'Maximum seller-to-customer straight-line distance among distinct order sellers, using median geolocation per ZIP-code prefix',
                          'max_distance_km': safe_quantiles(distance_summary),
                          'bands':dict(sorted(distance_bands.items())),
                          'distinct_sellers_in_complete_geo_orders':dict(sorted(distinct_seller_count.items()))},
        'descriptive_label_check':{'period':'2017-09 through 2018-05 only; development outcomes', 'late_by_max_distance_band':{k:{'orders':v[0], 'late':v[1], 'rate':round(v[1]/v[0],6)} for k,v in sorted(late_by_distance.items())}},
        'duration_target_feasibility':{
            'retrospective_delivered_duration_days':safe_quantiles(known_duration_days),
            'eligible_label_counts':dict(sorted(eligibility.items())),
            'censoring_status':'NOT IDENTIFIED: non-delivered records lack verified observation end and competing-event classification',
        },
        'model_suitability':{
            'geospatial_distance_enrichment':'FEASIBLE ONLY AS PROVISIONAL ZIP-PREFIX STRAIGHT-LINE PROXY IF COVERAGE, STATE AGREEMENT, AND SPREAD ARE ACCEPTABLE',
            'catboost_tabular':'FEASIBLE FOR CONTROLLED DEVELOPMENT COMPARISON; categorical provenance and point-in-time validity still unproven',
            'duration_regression':'FEASIBLE AS RETROSPECTIVE DELIVERED-ONLY RESEARCH; cannot interpret as all-orders delivery forecasts',
            'survival_competing_risks':'BLOCKED until valid censoring cutoff, event histories and non-delivery status semantics are established',
            'kmeans_pca':'OPTIONAL controlled feature ablations; fit transformations only on training cohorts',
            'markov_process':'NOT JUSTIFIED without trustworthy timestamped transition histories',
            'monte_carlo':'POSSIBLE scenario/uncertainty simulation once predictive duration distributions are validated',
        },
        'limitations':[
            'ZIP-prefix coordinates are approximate administrative locations, not actual seller/customer addresses or road-network distance.',
            'Multiple geolocation rows per prefix are aggregated using median latitude and longitude; spread and cross-state mismatches are audited.',
            'Geolocation file contains no observation timestamps; purchase-time availability not independently verified.',
            'Distance bands and late rates are descriptive; confounding, historical selection bias, and post-hoc exploration prevent causal claims.',
            'Current existing late target selects retrospectively delivered orders; no independent deployment or general-population validity.',
            'Only September 2017-May 2018 outcomes enter the distance-stratified label audit. Overall eligibility and duration summaries cover retrospective records and are not independent held-out evaluation.',
        ]
    }


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,default=Path('local_data/olist_raw'))
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    try:
        result=audit(a.data_dir)
        a.output.parent.mkdir(parents=True, exist_ok=True)
        with a.output.open('x', encoding='utf8') as f:
            json.dump(result,f,indent=2)
            f.write('\n')
        print(json.dumps(result,indent=2))
    except (OSError,ValueError,KeyError,csv.Error) as exc:
        p.exit(1,f'Olist geospatial feasibility audit refused: {exc}\n')

if __name__=='__main__':
    main()
