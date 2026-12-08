"""Validation-only complaint-category evaluation of the existing NYC 311 baseline.

2024: model fitting. 2025: per-category evaluation. 2026: never read for evaluation.
No model selection or threshold tuning; comparison uses a fixed 0.45 threshold
from the previously reported baseline. This is diagnostic, not a final test.
Requires numpy and scikit-learn.
"""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_fscore_support

from train_nyc311_baseline import FEATURES, fit_model, prep, read_data

THRESHOLD = 0.45


def evaluate(folder: Path, minimum_rows=300, minimum_each_class=20):
    rows, y, years, fingerprint = read_data(folder)
    train_idx = np.flatnonzero(years == 2024)
    val_idx = np.flatnonzero(years == 2025)
    if len(train_idx) < 100 or len(val_idx) < 100:
        raise ValueError('Insufficient training or validation rows')
    models = {}
    for name, fields in [('complaint_type_only', ('complaint_type',)), ('request_time_features', FEATURES)]:
        model = fit_model(name, prep([rows[i] for i in train_idx], fields), y[train_idx], fields)
        models[name] = model.predict_proba(prep([rows[i] for i in val_idx], fields))[:, 1]
    groups = defaultdict(list)
    train_categories = {rows[i]['complaint_type'] for i in train_idx}
    for local_index, row_index in enumerate(val_idx):
        groups[rows[row_index]['complaint_type']].append(local_index)
    details=[]
    for name, indexes in groups.items():
        yy=y[val_idx[indexes]]
        pos=int(yy.sum()); neg=int(len(yy)-pos)
        if len(indexes)<minimum_rows or min(pos,neg)<minimum_each_class:
            continue
        entry={'complaint_type':name,'rows':len(indexes),'positive':pos,
               'positive_rate':round(pos/len(indexes),6),'seen_in_2024':name in train_categories,'models':{}}
        for model_name, scores in models.items():
            prob=scores[indexes]
            pred=(prob>=THRESHOLD).astype(int)
            precision,recall,f1,_=precision_recall_fscore_support(yy,pred,average='binary',zero_division=0)
            entry['models'][model_name]={
                'average_precision':round(float(average_precision_score(yy,prob)),6),
                'roc_auc':round(float(roc_auc_score(yy,prob)),6),
                'precision':round(float(precision),6),'recall':round(float(recall),6),
                'f1':round(float(f1),6)}
        entry['incremental_ap']=round(entry['models']['request_time_features']['average_precision']-entry['models']['complaint_type_only']['average_precision'],6)
        details.append(entry)
    details.sort(key=lambda z:(-z['rows'],z['complaint_type']))
    unseen=[i for i in val_idx if rows[i]['complaint_type'] not in train_categories]
    return {
        'status':'NYC311_VALIDATION_CATEGORY_DIAGNOSTIC',
        'csv_sha256':fingerprint,
        'train_year':2024,'validation_year':2025,'test_year':2026,
        'test_year_scored':False,'fixed_threshold_from_prior_baseline':THRESHOLD,
        'validation_rows':len(val_idx),
        'new_category_validation_rows':len(unseen),
        'new_category_validation_share':round(len(unseen)/len(val_idx),6),
        'minimum_category_rows':minimum_rows,
        'minimum_positive_and_negative_per_category':minimum_each_class,
        'eligible_categories':len(details),
        'categories':details,
        'limitations':[
            'Within-category results are computed on 2025 validation data, not an untouched test.',
            'Complaint-only predictions are nearly constant within a complaint type; any AP advantage of the full model captures within-type ranking.',
            'Only eligible categories with both classes are shown; this is deliberately not a micro-average.',
            'Closed-case selection bias and creation-time feature provenance remain unresolved.',
            'One September week per year is insufficient for season-independent generalisation.'
        ]
    }


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-dir',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--minimum-rows',type=int,default=300)
    p.add_argument('--minimum-each-class',type=int,default=20)
    args=p.parse_args()
    if args.output.exists(): p.error('Output exists; refusing to overwrite it')
    if args.minimum_rows<1 or args.minimum_each_class<1: p.error('minimum counts must be positive')
    report=evaluate(args.dataset_dir,args.minimum_rows,args.minimum_each_class)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='categories'},indent=2))
    print('Top eligible categories:')
    for r in report['categories'][:15]:
        print(f"{r['complaint_type'][:32]:32} n={r['rows']:5d} late={r['positive_rate']:.2%} AP_gain={r['incremental_ap']:+.3f}")
    print(f'Report saved to {args.output}')

if __name__=='__main__': main()
