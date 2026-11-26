"""Return a bounded preview of the first instrumented CTA in an IKET export."""

from functools import lru_cache

from lab import read_json


@lru_cache(maxsize=8)
def preview(path, modified_ns):
    trace = read_json(path)
    locations, names = trace["locationTable"], trace["stringTable"]
    for launch in trace["launches"]:
        cta = None
        intervals = []
        for entry in launch["ranges"]:
            if not entry.get("warpLocIdxs") or not entry.get("startTs"):
                continue
            start, end = entry["startTs"], entry["endTs"]
            index, name = entry["warpLocIdxs"][0], entry["rangeNameIdx"]
            if end <= start or not (0 <= index < len(locations) and 0 <= name < len(names)):
                continue
            location = locations[index]
            if cta is None:
                cta = location["ctaId"]
            if location["ctaId"] == cta:
                intervals.append((start, end, location["warpId"], names[name]))
        if intervals:
            intervals.sort()
            limit = 400
            origin = intervals[0][0]
            spans = [dict(start_ns=start - origin, end_ns=end - origin, warp=warp, phase=phase)
                     for start, end, warp, phase in intervals[:limit]]
            return dict(cta=cta, spans=spans, truncated=len(intervals) > limit,
                        duration_ns=max(span["end_ns"] for span in spans))
    return None
