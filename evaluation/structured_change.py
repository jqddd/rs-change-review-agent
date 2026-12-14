"""Score time-series events and same-frame point changes against independent labels."""
from collections import defaultdict
from datetime import date

import numpy as np

from evaluation.core import counts, metrics, ratio


def _events(rows):
    grouped = defaultdict(set)
    for row in rows:
        site = row["site_id"]
        if not isinstance(site, str) or not site.strip():
            raise ValueError("Events require a stable, nonempty site_id")
        day = date.fromisoformat(row["date"]).toordinal()
        if day in grouped[site]:
            raise ValueError("Duplicate event date for the same site")
        grouped[site].add(day)
    return grouped


def _match_days(predicted, expected, tolerance):
    """Maximize one-to-one matches, then minimize total absolute date error."""
    reference = sorted(expected)
    previous = [(0, 0)] * (len(reference) + 1)
    for day in sorted(predicted):
        current = [(0, 0)]
        for index, truth in enumerate(reference, start=1):
            best = max(previous[index], current[-1])
            delay = abs(day - truth)
            if delay <= tolerance:
                matches, neg_error = previous[index - 1]
                best = max(best, (matches + 1, neg_error - delay))
            current.append(best)
        previous = current
    matches, neg_error = previous[-1]
    return matches, -neg_error


def score_events(predicted, expected, tolerance_days):
    if type(tolerance_days) is not int or tolerance_days < 0:
        raise ValueError("tolerance_days must be a nonnegative integer")
    predictions, truth = _events(predicted), _events(expected)
    tp = fp = fn = error = 0
    for site in predictions.keys() | truth.keys():
        trial, labels = predictions.get(site, ()), truth.get(site, ())
        matches, delay_sum = _match_days(trial, labels, tolerance_days)
        tp += matches
        fp += len(trial) - matches
        fn += len(labels) - matches
        error += delay_sum
    return {"tolerance_days": tolerance_days, "tp": tp, "fp": fp, "fn": fn,
            "precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn),
            "f1": ratio(2 * tp, 2 * tp + fp + fn), "mean_abs_delay_days": ratio(error, tp)}


def _point_rows(rows):
    indexed = {}
    for row in rows:
        identifier = row["point_id"]
        if type(identifier) not in (int, str) or identifier == "" or identifier in indexed:
            raise ValueError("Points require unique IDs from the reference cloud")
        if type(row["valid"]) is not bool:
            raise ValueError("Point validity must be explicitly true or false")
        indexed[identifier] = row
    return indexed


def score_points(predicted, expected):
    frame = predicted["frame_id"]
    if (not isinstance(frame, str) or not frame.strip() or frame != expected["frame_id"]
            or predicted["units"] != "m" or expected["units"] != "m"):
        raise ValueError("Point evidence must use the same declared coordinate frame and metre units")
    trial, truth = _point_rows(predicted["points"]), _point_rows(expected["points"])
    if not trial.keys() <= truth.keys():
        raise ValueError("Predicted point IDs must come from the annotated reference cloud")
    valid_truth = sum(row["valid"] for row in truth.values())
    predicted_classes, reference_classes, signed_errors = [], [], []
    for identifier, label in truth.items():
        estimate = trial.get(identifier)
        if not label["valid"] or not estimate or not estimate["valid"]:
            continue
        for row in (estimate, label):
            if type(row["changed"]) is not bool:
                raise ValueError("Supported points require a boolean changed label")
            distance = row["signed_distance_m"]
            if type(distance) not in (int, float) or not np.isfinite(distance):
                raise ValueError("Supported points require a finite signed distance in metres")
        predicted_classes.append(estimate["changed"])
        reference_classes.append(label["changed"])
        signed_errors.append(estimate["signed_distance_m"] - label["signed_distance_m"])
    errors = np.asarray(signed_errors, dtype=np.float64)
    return {"valid_reference_points": valid_truth, "scored_points": len(errors),
            "coverage": ratio(len(errors), valid_truth),
            "classification_on_scored_points": metrics(counts(predicted_classes, reference_classes)),
            "mae_m": float(np.abs(errors).mean()) if errors.size else None,
            "rmse_m": float(np.sqrt(np.square(errors).mean())) if errors.size else None}
