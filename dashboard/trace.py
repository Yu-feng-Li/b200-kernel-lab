"""Index instrumented CTA ranges while preserving integer nanosecond offsets."""
from collections import defaultdict
from functools import lru_cache

from lab import read_json


@lru_cache(maxsize=2)
def _index(path, modified_ns):
    trace = read_json(path)
    locations, names = trace["locationTable"], trace["stringTable"]
    groups = defaultdict(list)
    for launch_id, launch in enumerate(trace["launches"]):
        for entry in launch["ranges"]:
            indices = entry.get("warpLocIdxs")
            if not indices or entry.get("startTs") is None:
                continue
            start, end = entry["startTs"], entry["endTs"]
            index, name = indices[0], entry["rangeNameIdx"]
            if end <= start or not (0 <= index < len(locations) and 0 <= name < len(names)):
                continue
            loc = locations[index]
            groups[(launch_id, tuple(loc["ctaId"]))].append((start, end, loc["warpId"], names[name]))
    catalog = []
    for (launch, coords), spans in groups.items():
        spans.sort()
        start = spans[0][0]
        end = max(row[1] for row in spans)
        catalog.append(dict(launch=launch, cta=list(coords), start=start, end=end, duration_ns=end-start,
                            count=len(spans)))
    if catalog:
        origin = min(item["start"] for item in catalog)
        for item in catalog:
            item["start_ns"] = item.pop("start") - origin
            item["end_ns"] = item.pop("end") - origin
    return catalog, groups


def preview(path, modified_ns, cta=None, launch=0):
    catalog, groups = _index(path, modified_ns)
    if not catalog:
        return None
    item = catalog[0] if cta is None else next(
        (r for r in catalog if r["launch"] == launch and r["cta"] == cta), None)
    if item is None:
        return None
    spans = groups[item["launch"], tuple(item["cta"])]
    origin = spans[0][0]
    ranked = sorted(catalog, key=lambda row: row["duration_ns"])
    return dict(cta=item["cta"], launch=item["launch"], ctas=catalog, truncated=False,
                landmarks=dict(earliest=min(catalog, key=lambda r: r["start_ns"]),
                               median=ranked[len(ranked)//2], tail=max(catalog, key=lambda r: r["end_ns"])),
                duration_ns=item["duration_ns"], spans=[
                    dict(start_ns=s-origin, end_ns=e-origin, warp=w, phase=p) for s,e,w,p in spans])
