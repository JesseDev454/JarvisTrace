"""Natural-language query normalizer and structured attribute/spatial/OCR/temporal parser."""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

CATEGORY_SYNONYMS: dict[str, tuple[str, ...]] = {
    "laptop": ("laptop", "laptops", "notebook computer", "macbook", "chromebook"),
    "notebook": ("notebook", "notebooks", "spiral notebook", "notepad", "jotter", "exercise book"),
    "textbook": ("textbook", "textbooks", "book", "books", "hardcover book", "manual"),
    "bottle": ("water bottle", "bottle", "bottles", "flask", "thermos"),
    "backpack": ("backpack", "backpacks", "rucksack", "knapsack", "school bag"),
    "handbag": ("handbag", "handbags", "shoulder bag", "tote bag", "purse", "messenger bag", "bag"),
    "suitcase": ("suitcase", "suitcases", "luggage", "wheeled suitcase", "trolley bag", "rolling bag", "handled case", "carrying case", "briefcase", "hard case"),
    "phone": ("cell phone", "mobile phone", "smartphone", "iphone", "phone", "phones"),
    "charger": ("charger", "power adapter", "charging brick", "laptop charger", "usb charger"),
    "power bank": ("power bank", "powerbank", "portable charger", "battery pack"),
    "earbud case": ("earbud case", "earbuds case", "airpods case", "earphone case", "earbuds"),
    "wallet": ("wallet", "wallets", "cardholder", "billfold"),
    "umbrella": ("umbrella", "umbrellas"),
    "chair": ("chair", "chairs", "seat", "bench"),
    "cup": ("cup", "mug", "coffee mug", "coffee cup"),
    "box": ("cardboard box", "box", "carton"),
    "helmet": ("motorcycle helmet", "helmet"),
    "fan": ("tabletop fan", "desk fan", "fan"),
    "clock": ("wall clock", "round wall clock", "clock"),
    "guitar": ("acoustic guitar", "guitar"),
}

COLOR_WORDS: tuple[str, ...] = (
    "black", "white", "red", "blue", "green", "yellow", "orange", "purple",
    "pink", "brown", "gray", "grey", "silver", "gold", "dark", "navy", "transparent", "clear",
)

PART_COLOR_PATTERNS: list[tuple[str, str]] = [
    (r"\b(black|white|red|blue|green|yellow|orange|purple|pink|brown|gray|grey|silver)\s+(?:circular\s+|round\s+)?(sticker|cap|lid|zipper|zip|handle|strap|stripes?|stripe|trim|case|cover|wheels?)\b", "part_color"),
    (r"\b(transparent|clear)\s+(case|cover|bottle)\b", "part_material"),
]

# Clothing / carrier context colors must not be misattributed to the portable object's primary color
CARRIER_CLOTHING_PATTERN = re.compile(
    r"\b(black|white|red|blue|green|yellow|orange|purple|pink|brown|gray|grey|silver|dark|navy)\s+"
    r"(?:t-?shirt|shirt|jacket|coat|hoodie|sweater|dress|pants|trousers|jeans|shorts|vest|polo|blouse|uniform|suit|top)\b"
)

MARKING_KEYWORDS: tuple[str, ...] = (
    "circular sticker", "round sticker", "sticker", "logo", "torn corner", "ripped corner",
    "white stripes", "stripes", "striped", "red zipper", "zipper", "spiral", "transparent case",
    "yellow cap", "white cover illustration", "illustration", "scratches", "scratch", "whee",
)

SPATIAL_PATTERNS: list[tuple[str, str]] = [
    (r"\b(?:beside|next to|adjacent to)\b", "beside"),
    (r"\b(?:on top of|resting on|placed on|sitting on|on)\b", "on"),
    (r"\b(?:underneath|under|beneath|below)\b", "underneath"),
    (r"\b(?:inside|in)\b", "inside"),
    (r"\b(?:near|close to|by)\b", "near"),
]

TEMPORAL_PATTERNS: list[tuple[str, str]] = [
    (r"\b(?:was moved|being moved|moved|relocated|shifted)\b", "moved"),
    (r"\b(?:was placed|being placed|placed|put down|set down|left on|dropped)\b", "placed"),
    (r"\b(?:picked up|being picked up|lifted|taken|removed)\b", "picked_up"),
    (r"\b(?:first appeared|first seen|earliest appearance|entered)\b", "first_appeared"),
    (r"\b(?:last recorded appearance|last appeared|last seen|latest appearance)\b", "last_appeared"),
]

CARRYING_ACTION_PATTERN = re.compile(
    r"\b(?:carrying|holding|wheeling|pulling|dragging|walking\s+with|transporting)\b"
)


@dataclass
class ParsedQuery:
    raw_query: str
    normalized_query: str
    target_category: str | None = None
    category_aliases: list[str] = field(default_factory=list)
    primary_colors: list[str] = field(default_factory=list)
    part_attributes: list[dict[str, str]] = field(default_factory=list)
    markings: list[str] = field(default_factory=list)
    ocr_terms: list[str] = field(default_factory=list)
    spatial_relation: dict[str, str] | None = None
    temporal_intent: str | None = None
    action_intent: str | None = None
    complexity: str = "category"
    requires_fine_detail: bool = False
    requires_ocr: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_query": self.raw_query,
            "normalized_query": self.normalized_query,
            "target_category": self.target_category,
            "category_aliases": self.category_aliases,
            "primary_colors": self.primary_colors,
            "part_attributes": self.part_attributes,
            "markings": self.markings,
            "ocr_terms": self.ocr_terms,
            "spatial_relation": self.spatial_relation,
            "temporal_intent": self.temporal_intent,
            "action_intent": self.action_intent,
            "complexity": self.complexity,
            "requires_fine_detail": self.requires_fine_detail,
            "requires_ocr": self.requires_ocr,
        }


def _find_categories(text_lower: str) -> list[tuple[int, str]]:
    """Find all mentioned portable-object categories ordered by character offset."""
    hits: list[tuple[int, int, str]] = []
    for canonical, syns in CATEGORY_SYNONYMS.items():
        for syn in sorted(syns, key=len, reverse=True):
            m = re.search(rf"\b{re.escape(syn)}\b", text_lower)
            if m:
                hits.append((m.start(), -len(syn), canonical))
                break
    hits.sort()
    # Deduplicate overlapping spans (e.g. "water bottle" vs "bottle" or "notebook" vs "book")
    seen: list[tuple[int, str]] = []
    for pos, _, cat in hits:
        if all(cat != existing for _, existing in seen):
            # Avoid matching generic "book" when "notebook" or "textbook" already matched at same region
            if cat == "textbook" and any(c == "notebook" and abs(p - pos) <= 6 for p, c in seen):
                continue
            seen.append((pos, cat))
    return seen


def parse_query(query: str) -> ParsedQuery:
    raw = str(query or "").strip()
    norm = re.sub(r"^(?:find|locate|search for|show me|look for|retrieve)\s+(?:footage of\s+)?(?:when\s+)?(?:the\s+|an?\s+)?", "", raw, flags=re.I).strip(" .?!")
    lower = raw.lower()

    cats = _find_categories(lower)
    target_cat = cats[0][1] if cats else None
    aliases = list(CATEGORY_SYNONYMS.get(target_cat, ())) if target_cat else []

    # Extract part-specific colors/materials first so they are not confused with object primary color
    part_attrs: list[dict[str, str]] = []
    consumed_color_spans: list[tuple[int, int]] = []
    for pat, kind in PART_COLOR_PATTERNS:
        for m in re.finditer(pat, lower):
            col = m.group(1).replace("grey", "gray")
            part = m.group(2)
            part_attrs.append({"color": col, "part": part, "kind": kind, "phrase": m.group(0)})
            consumed_color_spans.append(m.span())
    for m in CARRIER_CLOTHING_PATTERN.finditer(lower):
        consumed_color_spans.append(m.span())

    # Primary object color: color words not consumed by a part/component phrase and not modifying the spatial anchor
    anchor_pos = cats[1][0] if len(cats) >= 2 else len(lower)
    primary_colors: list[str] = []
    for cw in COLOR_WORDS:
        for m in re.finditer(rf"\b{cw}\b", lower):
            if any(a <= m.start() < b for a, b in consumed_color_spans):
                continue
            if m.start() >= anchor_pos - 12 and len(cats) >= 2:
                continue
            canon_c = "gray" if cw == "grey" else ("black" if cw == "dark" else cw)
            if canon_c not in primary_colors:
                primary_colors.append(canon_c)

    # Distinctive markings/components
    markings: list[str] = []
    for mk in MARKING_KEYWORDS:
        if mk in lower:
            markings.append(mk)
    for pa in part_attrs:
        if pa["phrase"] not in markings:
            markings.append(pa["phrase"])

    # OCR terms: explicit titled/labeled/reading phrases, quoted text, course codes, uppercase acronyms
    ocr_terms: list[str] = []
    for m in re.finditer(r'["\']([^"\']{2,80})["\']', raw):
        ocr_terms.append(m.group(1).strip())
    for m in re.finditer(r"\b(?:titled|labeled|labelled|marked|saying|reading|with text)\s+([A-Za-z0-9][A-Za-z0-9 \-_:]{1,60}?)(?:\s+(?:on|in|with|beside|near)\b|[.?!,]|$)", raw, flags=re.I):
        term = m.group(1).strip(" .?!,\"'")
        if term and term not in ocr_terms:
            ocr_terms.append(term)
    # Course codes / alphanumeric IDs like "SEN 403", "CSC 999", "20000mAh"
    for m in re.finditer(r"\b([A-Z]{2,5}\s*\d{2,4})\b", raw):
        term = m.group(1).strip()
        if term not in ocr_terms:
            ocr_terms.append(term)
    # Uppercase brand/sticker tokens like "NASA", "HYDRO", "IBM" (3+ uppercase letters)
    for m in re.finditer(r"\b([A-Z]{3,10})\b", raw):
        tok = m.group(1)
        if tok not in {"CCTV", "RTSP", "USB", "LED", "LCD", "PDF", "FYP"} and tok not in ocr_terms:
            # Ensure not already a substring of an extracted OCR phrase
            if not any(tok.lower() in existing.lower() for existing in ocr_terms):
                ocr_terms.append(tok)

    # Spatial relation between primary target and second mentioned category
    spatial: dict[str, str] | None = None
    if len(cats) >= 2:
        p1, c1 = cats[0]
        p2, c2 = cats[1]
        between = lower[p1:p2]
        for pat, rel in SPATIAL_PATTERNS:
            if re.search(pat, between):
                spatial = {"subject": c1, "relation": rel, "anchor": c2}
                break

    # Temporal intent & active carrying/transport intent
    temporal: str | None = None
    for pat, intent in TEMPORAL_PATTERNS:
        if re.search(pat, lower):
            temporal = intent
            break
    action_intent: str | None = "carrying" if CARRYING_ACTION_PATTERN.search(lower) else None

    requires_ocr = bool(ocr_terms)
    requires_fine = bool(markings or part_attrs or ocr_terms or len(primary_colors) >= 1)
    if requires_ocr:
        complexity = "ocr"
    elif temporal:
        complexity = "temporal"
    elif spatial:
        complexity = "spatial"
    elif markings or part_attrs:
        complexity = "distinctive_feature"
    elif primary_colors:
        complexity = "attribute"
    else:
        complexity = "category"

    return ParsedQuery(
        raw_query=raw,
        normalized_query=norm or raw,
        target_category=target_cat,
        category_aliases=aliases,
        primary_colors=primary_colors,
        part_attributes=part_attrs,
        markings=markings,
        ocr_terms=ocr_terms,
        spatial_relation=spatial,
        temporal_intent=temporal,
        action_intent=action_intent,
        complexity=complexity,
        requires_fine_detail=requires_fine,
        requires_ocr=requires_ocr,
    )
