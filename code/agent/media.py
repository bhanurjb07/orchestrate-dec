"""Creative descriptions: what an ad's image or video visibly shows, described once per file and model.

describe_creative(ad, provider, config) -> CreativeFacts
- Images: the image (long side at most 768 px) goes to the media model, which lists visible elements
  (product, people, setting, on-image text, offer, logo, CTA) with a short location note each.
- Videos: frames chosen by frames.select_timestamps (a regular grid plus the start and end of every
  segment window measured on that file), each labelled with its t_ms. The model returns a timeline,
  the opening scene, and the first frame showing the product, the offer and the CTA. Timecodes
  (MM:SS) are computed here from t_ms, not taken from the model.
- Ad copy and CTA always come from ads.sqlite, never from the model.
- The reply must pass a schema in the subset Gemini and Anthropic both accept, plus checks that every
  t_ms is one of the frames sent. One retry with the listed problems; then MediaError.
- Results are cached in cache/media/<ad_id>.json under the key "<sha256 of the file>:<model>:<prompt
  version>". Ads that share a file reuse the description, so each file is described once per model.
- Offline (config.offline), or with no media file, nothing is sent: the status says why.
"""

from __future__ import annotations

import hashlib
import json
import mimetypes
import os
import re
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from agent.config import CODE_DIR
from agent.data import Ad, Dataset
from agent.frames import extract_frames, image_jpeg, probe_video, select_timestamps, timecode
from agent.messages import AssistantTurn, UserImage, UserText

MEDIA_PROMPT_FILE = CODE_DIR / "prompts" / "media_describe.md"
MEDIA_CACHE_DIR = CODE_DIR / "cache" / "media"
MAX_ELEMENTS = 12
MAX_OUTPUT_TOKENS = 4096
ELEMENT_KINDS = ["product", "people", "setting", "text", "offer", "logo", "cta", "other"]
FIRST_SEEN = ("product", "offer", "cta")

_TEXT = {"type": "string", "nullable": True, "description": "Visible text, verbatim; null if none."}

IMAGE_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string", "description": "One sentence: what the image shows."},
        "elements": {"type": "array", "description": "Visible elements, at most 12.", "items": {
            "type": "object",
            "properties": {
                "kind": {"type": "string", "enum": ELEMENT_KINDS},
                "description": {"type": "string", "description": "What is visible, one short sentence."},
                "location": {"type": "string", "description": "Where in the frame, e.g. 'top third'."},
                "text": _TEXT,
            },
            "required": ["kind", "description", "location", "text"]}},
    },
    "required": ["summary", "elements"],
}

VIDEO_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string", "description": "One sentence: what the video shows."},
        "opening_scene": {"type": "string", "description": "What the first 3 seconds show."},
        "timeline": {"type": "array", "description": "One entry per frame, in order.", "items": {
            "type": "object",
            "properties": {
                "t_ms": {"type": "integer", "description": "The frame's t_ms label."},
                "visible": {"type": "string", "description": "What is visible, one short sentence."},
                "on_screen_text": _TEXT,
            },
            "required": ["t_ms", "visible", "on_screen_text"]}},
        **{f"first_{k}_ms": {"type": "integer", "nullable": True,
                             "description": f"t_ms of the first frame showing the {k}; null if none."}
           for k in FIRST_SEEN},
    },
    "required": ["summary", "opening_scene", "timeline", *[f"first_{k}_ms" for k in FIRST_SEEN]],
}


class MediaError(Exception):
    """The media model's description could not be used."""


# ---------- schema checks ----------

_TYPES: dict[str, Callable[[Any], bool]] = {
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
}


def schema_errors(value: Any, schema: dict, path: str = "$") -> list[str]:
    """Problems with value against a schema in the shared subset (type, nullable, enum, properties,
    required, items). Objects are closed: unknown keys are errors."""
    if value is None:
        return [] if schema.get("nullable") else [f"{path}: null not allowed"]
    kind = schema.get("type")
    if kind and not _TYPES[kind](value):
        return [f"{path}: expected {kind}, got {type(value).__name__}"]
    errors = []
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: {value!r} not one of {schema['enum']}")
    if kind == "object":
        props = schema.get("properties", {})
        errors += [f"{path}.{k}: missing" for k in schema.get("required", []) if k not in value]
        errors += [f"{path}.{k}: unexpected field" for k in value if k not in props]
        for k, sub in props.items():
            if k in value:
                errors += schema_errors(value[k], sub, f"{path}.{k}")
    if kind == "array" and "items" in schema:
        for i, item in enumerate(value):
            errors += schema_errors(item, schema["items"], f"{path}[{i}]")
    return errors


def description_errors(media_type: str, data: Any, frame_times: list[int] | None = None) -> list[str]:
    """Schema problems plus content checks: element count, and for videos every t_ms one of the frames
    sent, each at most once and in order."""
    schema = VIDEO_SCHEMA if media_type == "video" else IMAGE_SCHEMA
    errors = schema_errors(data, schema)
    if errors:
        return errors
    if media_type == "image":
        if not data["elements"]:
            errors.append("$.elements: empty")
        if len(data["elements"]) > MAX_ELEMENTS:
            errors.append(f"$.elements: {len(data['elements'])} entries, at most {MAX_ELEMENTS}")
        return errors
    sent = set(frame_times or [])
    times = [e["t_ms"] for e in data["timeline"]]
    if not times:
        errors.append("$.timeline: empty")
    errors += [f"$.timeline: t_ms {t} is not one of the frames sent" for t in times if t not in sent]
    if len(set(times)) != len(times) or times != sorted(times):
        errors.append("$.timeline: t_ms values must be unique and in order")
    for k in FIRST_SEEN:
        t = data[f"first_{k}_ms"]
        if t is not None and t not in sent:
            errors.append(f"$.first_{k}_ms: {t} is not one of the frames sent")
    return errors


# ---------- result ----------

@dataclass
class CreativeFacts:
    """What one ad's creative visibly shows. ad_copy and cta always come from ads.sqlite."""
    ad_id: str
    status: str  # described | not_described | no_media
    media_type: str  # image | video | none
    ad_copy: str
    cta: str | None
    media_path: str | None = None
    media_sha256: str | None = None
    model: str | None = None
    prompt_version: str | None = None
    described_at: str | None = None
    summary: str | None = None
    elements: list[dict] = field(default_factory=list)  # images
    duration_ms: int | None = None  # videos
    frame_size: list[int] | None = None
    frame_times_ms: list[int] = field(default_factory=list)
    timeline: list[dict] = field(default_factory=list)
    opening_scene: str | None = None
    first_seen: dict[str, dict | None] = field(default_factory=dict)
    reason: str | None = None

    def to_dict(self) -> dict:
        """Plain JSON; empty lists, empty dicts and Nones dropped."""
        return {k: v for k, v in asdict(self).items() if v not in (None, [], {})}

    @classmethod
    def from_dict(cls, data: dict) -> "CreativeFacts":
        """Inverse of to_dict (unknown keys ignored)."""
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{"ad_copy": "", "cta": None, **{k: v for k, v in data.items() if k in known}})


def with_database_copy(facts: CreativeFacts, ad: Ad) -> CreativeFacts:
    """The facts for this ad, with copy and CTA taken from the database row."""
    facts.ad_id, facts.ad_copy, facts.cta, facts.media_path = ad.ad_id, ad.ad_copy, ad.cta, ad.media_path
    return facts


# ---------- helpers ----------

def media_prompt() -> tuple[str, str]:
    """(version, system instruction) of the media prompt."""
    text = MEDIA_PROMPT_FILE.read_text(encoding="utf-8")
    first, _, rest = text.partition("\n")
    match = re.fullmatch(r'PROMPT_VERSION = "([^"]+)"', first.strip())
    if not match:
        raise ValueError(f"{MEDIA_PROMPT_FILE} must start with PROMPT_VERSION = \"...\"")
    return match.group(1), rest.strip()


def media_type_of(media_path: str | None) -> str:
    """image, video or none, from the file extension."""
    mime = mimetypes.guess_type(media_path)[0] if media_path else None
    kind = mime.split("/")[0] if mime else "none"
    return kind if kind in ("image", "video") else "none"


_SHA_CACHE: dict[tuple, str] = {}


def file_sha256(path: Path) -> str:
    """sha256 of a file's bytes (memoised by path, size and mtime)."""
    stat = path.stat()
    memo = (str(path.resolve()), stat.st_size, stat.st_mtime_ns)
    if memo not in _SHA_CACHE:
        _SHA_CACHE[memo] = hashlib.sha256(path.read_bytes()).hexdigest()
    return _SHA_CACHE[memo]


def media_key(sha256: str, model: str, prompt_version: str) -> str:
    """The cache key of one description."""
    return f"{sha256}:{model}:{prompt_version}"


def _cache_file(cache_dir: Path, ad_id: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_\-]+", ad_id):
        raise ValueError(f"unsafe ad_id for a cache file name: {ad_id!r}")
    return cache_dir / f"{ad_id}.json"


def _read_entries(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("entries", {})
    except (OSError, ValueError):
        return {}


def store(cache_dir: Path, ad_id: str, key: str, facts: CreativeFacts) -> None:
    """Add one description to the ad's cache file (atomic replace)."""
    path = _cache_file(cache_dir, ad_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    entries = _read_entries(path)
    entries[key] = facts.to_dict()
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"ad_id": ad_id, "entries": entries}, f, ensure_ascii=False, indent=1, sort_keys=True)
    os.replace(tmp, path)


def lookup(cache_dir: Path, ad_id: str, key: str) -> CreativeFacts | None:
    """The cached description under this key: the ad's own file first, then any other ad that shares
    the same file bytes, model and prompt version."""
    own = _read_entries(_cache_file(cache_dir, ad_id)).get(key)
    if own:
        return CreativeFacts.from_dict(own)
    if cache_dir.is_dir():
        for path in sorted(cache_dir.glob("*.json")):
            entry = _read_entries(path).get(key)
            if entry:
                return CreativeFacts.from_dict(entry)
    return None


def cached_facts(ad: Ad, root: Path, cache_dir: Path = MEDIA_CACHE_DIR, model: str | None = None) -> CreativeFacts | None:
    """The cached description of this ad's current file under the current prompt version, for the
    given model (or the most recent of any model). None when there is none."""
    path = root / ad.media_path if ad.media_path else None
    if path is None or not path.is_file():
        return None
    version, _ = media_prompt()
    prefix = f"{file_sha256(path)}:"
    candidates = []
    for f in ([_cache_file(cache_dir, ad.ad_id)] + sorted(cache_dir.glob("*.json")) if cache_dir.is_dir() else []):
        for key, entry in _read_entries(f).items():
            if key.startswith(prefix) and key.endswith(f":{version}") and (model is None or entry.get("model") == model):
                candidates.append(entry)
        if candidates:
            break
    if not candidates:
        return None
    return with_database_copy(CreativeFacts.from_dict(max(candidates, key=lambda e: e.get("described_at") or "")), ad)


# ---------- describing ----------

def _conversation(media_type: str, path: Path, windows: list[tuple[int, int]],
                  frames_fn: Callable) -> tuple[list, dict]:
    """The user-side messages and facts known before the model call."""
    if media_type == "image":
        return [UserText("Describe this still image."), UserImage(image_jpeg(path))], {}
    meta = probe_video(path)
    duration_ms = int(round(meta["duration_s"] * 1000))
    frames = frames_fn(path, select_timestamps(duration_ms, windows))
    if not frames:
        raise MediaError(f"no frames could be decoded from {path.name}")
    messages: list = [UserText(f"Describe this video from {len(frames)} frames. The video lasts {duration_ms} ms.")]
    for t, jpeg in frames:
        messages += [UserText(f"Frame t_ms={t} ({timecode(t)})"), UserImage(jpeg)]
    return messages, {"duration_ms": duration_ms, "frame_size": meta["size"], "frame_times_ms": [t for t, _ in frames]}


def _reply_json(response: Any) -> Any:
    if response.parsed is not None:
        return response.parsed
    try:
        return json.loads(response.text)
    except (TypeError, ValueError):
        return None


def describe_creative(ad: Ad, provider: Any, config: Any, dataset: Dataset | None = None,
                      cache_dir: Path | None = None, frames_fn: Callable = extract_frames) -> CreativeFacts:
    """Describe what one ad's creative visibly shows (from the cache when possible)."""
    if dataset is None:
        from agent.agent import default_dataset  # late import: agent.agent imports the tools
        dataset = default_dataset()
    cache_dir = cache_dir or MEDIA_CACHE_DIR
    media_type = media_type_of(ad.media_path)
    base = CreativeFacts(ad_id=ad.ad_id, status="no_media", media_type=media_type, ad_copy=ad.ad_copy, cta=ad.cta,
                         media_path=ad.media_path)
    path = dataset.root / ad.media_path if ad.media_path else None
    if media_type == "none" or path is None or not path.is_file():
        base.reason = "no media file" if not ad.media_path else f"media file not found or unsupported: {ad.media_path}"
        return base
    version, system = media_prompt()
    model = config.media_model
    sha = file_sha256(path)
    key = media_key(sha, model, version)
    hit = lookup(cache_dir, ad.ad_id, key)
    if hit is not None:
        facts = with_database_copy(hit, ad)
        if not _read_entries(_cache_file(cache_dir, ad.ad_id)).get(key):
            store(cache_dir, ad.ad_id, key, facts)
        return facts
    base.media_sha256, base.model, base.prompt_version = sha, model, version
    if config.offline:
        base.status, base.reason = "not_described", "offline and no cached description"
        return base

    messages, known = _conversation(media_type, path, dataset.segment_windows(ad.media_path), frames_fn)
    schema = VIDEO_SCHEMA if media_type == "video" else IMAGE_SCHEMA
    conversation = list(messages)
    for attempt in range(2):
        response = provider.generate(model, system, conversation, response_schema=schema,
                                     max_output_tokens=MAX_OUTPUT_TOKENS, purpose=f"media:{ad.ad_id}",
                                     thinking_budget=0)
        data = _reply_json(response)
        errors = description_errors(media_type, data, known.get("frame_times_ms"))
        if not errors:
            break
        if attempt == 1:
            raise MediaError(f"description of {ad.ad_id} failed validation: {'; '.join(errors[:5])}")
        conversation += [AssistantTurn(response.provider, tuple(response.items)),
                         UserText("Your description failed these checks; send a corrected one: " + "; ".join(errors[:10]))]

    facts = CreativeFacts(ad_id=ad.ad_id, status="described", media_type=media_type, ad_copy=ad.ad_copy, cta=ad.cta,
                          media_path=ad.media_path, media_sha256=sha, model=model, prompt_version=version,
                          described_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                          summary=data["summary"], **known)
    if media_type == "image":
        facts.elements = [{k: v for k, v in e.items() if v is not None} for e in data["elements"]]
    else:
        facts.timeline = [{"t_ms": e["t_ms"], "timecode": timecode(e["t_ms"]), "visible": e["visible"],
                           **({"on_screen_text": e["on_screen_text"]} if e["on_screen_text"] else {})}
                          for e in data["timeline"]]
        facts.opening_scene = data["opening_scene"]
        facts.first_seen = {k: (None if data[f"first_{k}_ms"] is None else
                                {"t_ms": data[f"first_{k}_ms"], "timecode": timecode(data[f"first_{k}_ms"])})
                            for k in FIRST_SEEN}
    store(cache_dir, ad.ad_id, key, facts)
    return facts


def window_label(start_ms: int, end_ms: int) -> str:
    """A segment window as the samples cite it: MM:SS–MM:SS, with tenths when not a whole second."""
    def one(ms: int) -> str:
        tenths = round(ms / 100)
        seconds, tenth = divmod(tenths, 10)
        base = f"{seconds // 60:02d}:{seconds % 60:02d}"
        return base if tenth == 0 else f"{base}.{tenth}"
    return f"{one(start_ms)}–{one(end_ms)}"
