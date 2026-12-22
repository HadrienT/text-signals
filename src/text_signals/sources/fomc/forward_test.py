"""Forward test of the frozen FOMC model on the eight scheduled meetings of 2027.

The rules are in ``docs/case-studies/fomc-2027-forward-test.md``; everything the prediction
depends on is pinned in ``forward/fomc-2027/frozen.json`` (the *manifest*). The commands::

    python -m text_signals.sources.fomc.forward_test predict --date 2027-01-27
    python -m text_signals.sources.fomc.forward_test check
    python -m text_signals.sources.fomc.forward_test reproduce --last 12
    python -m text_signals.sources.fomc.forward_test evaluate
    python -m text_signals.sources.fomc.forward_test power

``predict`` fetches the statement, scores it and writes one timestamped JSON file. It refuses to
run when anything pinned has changed: source files, prompt, schema, decoding, the weights file
that the server really loaded, the server build, FinBERT, the dictionary. It then rescores a few
past statements (the *canaries*) through the same server, and refuses if one stored value is not
reproduced: that catches what no hash can see, such as a driver or a server flag.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
import statsmodels.api as sm
from pydantic import ValidationError

from text_signals.documents import Document
from text_signals.encoders import FINBERT, SPLITTER_VERSION, load_hf_classifier, score_document
from text_signals.fetch import Fetcher, sha256_bytes
from text_signals.lexicon import LM_SHA256, LM_VERSION, fetch_lm_dictionary, lm_score
from text_signals.llm import Decoding, ExtractionRecord, LLMClient, repair_procedure, text_sha256
from text_signals.sources.fomc.extraction import (
    SCHEMA_VERSION,
    STANCE_FIELDS,
    StatementExtraction,
    evidence_not_in_text,
    evidence_problems,
    tone_score,
)
from text_signals.sources.fomc.prompts import REPAIR_V1, STATEMENT_V2
from text_signals.sources.fomc.statements import parse_statement
from text_signals.sources.fomc.study import (
    BASELINES,
    CONTROL,
    OUTCOME,
    SCORE,
    press_conference_days,
    primary_sample,
)
from text_signals.sources.fomc.usmpd import fetch_usmpd, statement_changes

ROOT = Path("forward/fomc-2027")
MANIFEST = ROOT / "frozen.json"
PREDICTIONS = ROOT / "predictions"
CANARIES = ROOT / "canaries.json"
REHEARSALS = Path("data/processed/fomc/forward_rehearsals")
TAG = "fomc-2027-forward-test-v1"
STUDY_TABLE = Path("data/processed/fomc/study_table.csv")
STATEMENTS = Path("data/interim/fomc/statements.jsonl")
STATEMENT_URL = "https://www.federalreserve.gov/newsevents/pressreleases/monetary{:%Y%m%d}a.htm"

# The files whose content decides a prediction or its evaluation. A changed byte is refused.
PACKAGE = Path(__file__).resolve().parents[2]
SOURCES = (
    "documents.py",
    "encoders.py",
    "lexicon.py",
    "llm.py",
    "sources/fomc/extraction.py",
    "sources/fomc/forward_test.py",
    "sources/fomc/prompts.py",
    "sources/fomc/statements.py",
    "sources/fomc/usmpd.py",
)

MODEL_NAME = "phi-4"
MAX_REPAIRS = 1
# Baseline scores are floating point: FinBERT differs in its last digits between a CPU and a GPU.
# Its coefficient is -0.02 bp per unit, so this tolerance moves a prediction by nothing.
SCORE_TOLERANCE = 1e-4

Manifest = dict[str, Any]


class FrozenError(RuntimeError):
    """Something pinned in the manifest is not what is about to be used."""


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 24):
            digest.update(chunk)
    return digest.hexdigest()


def json_sha256(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def text_pins() -> dict[str, Any]:
    """The pins that need neither the network nor the model."""
    return {
        "sources": {name: file_sha256(PACKAGE / name) for name in SOURCES},
        "prompt": {
            "version": STATEMENT_V2.version,
            "sha256": json_sha256(STATEMENT_V2.model_dump()),
        },
        "repair_prompt": {
            "version": REPAIR_V1.version,
            "sha256": json_sha256(REPAIR_V1.model_dump()),
            "max_repairs": MAX_REPAIRS,
        },
        "schema": {
            "version": SCHEMA_VERSION,
            "sha256": json_sha256(StatementExtraction.model_json_schema()),
        },
        "decoding": Decoding().model_dump(),
        "stance_fields": list(STANCE_FIELDS),
        "finbert": {
            "model_id": FINBERT.model_id,
            "revision": FINBERT.revision,
            "weights_sha256": FINBERT.weights_sha256,
            "splitter_version": SPLITTER_VERSION,
        },
        "loughran_mcdonald": {"version": LM_VERSION, "sha256": LM_SHA256},
    }


def differences(expected: Any, actual: Any, path: str = "") -> list[str]:
    """The leaves of ``expected`` that ``actual`` does not hold, as readable lines."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        out = []
        for key in sorted({*expected, *actual}):
            name = f"{path}.{key}" if path else str(key)
            if key not in expected or key not in actual:
                out.append(f"{name}: {'not pinned' if key not in expected else 'missing'}")
            else:
                out += differences(expected[key], actual[key], name)
        return out
    return [] if expected == actual else [f"{path}: frozen {expected!r}, now {actual!r}"]


def load_manifest(path: Path = MANIFEST) -> Manifest:
    manifest: Manifest = json.loads(path.read_text("utf-8"))
    return manifest


def check_pins(manifest: Manifest, canaries: Path = CANARIES) -> None:
    found = differences(manifest["pins"], text_pins())
    if file_sha256(canaries) != manifest["canaries_sha256"]:
        found.append(f"{canaries}: sha256 differs from the manifest")
    if found:
        raise FrozenError("the frozen model has changed:\n  " + "\n  ".join(found))


def check_tag(path: Path = MANIFEST) -> str:
    """The commit of the freeze tag; refuses if it is absent or holds another manifest."""

    def git(*args: str) -> bytes:
        done = subprocess.run(["git", *args], capture_output=True, check=False)
        if done.returncode:
            raise FrozenError(
                f"the tag {TAG} is not in this clone (git fetch --tags): a prediction counts only "
                "once the maintainer has frozen the model. --rehearsal runs without it"
            )
        return done.stdout

    if git("show", f"{TAG}:{path.as_posix()}") != path.read_bytes():
        raise FrozenError(f"{path} is not the one of the tag {TAG}")
    return git("rev-list", "-n", "1", TAG).decode().strip()


# --- The language model ---------------------------------------------------------------------


def check_server(manifest: Manifest, base_url: str) -> dict[str, Any]:
    """The served model against the manifest: name, context, build, and the sha256 of the weights
    file at the path the server says it loaded."""
    props = httpx.get(f"{base_url}/props", timeout=30).raise_for_status().json()
    name, path = LLMClient(base_url).model_info()
    pin = manifest["model"]
    served = {
        "served_name": name,
        "build_info": props.get("build_info"),
        "n_ctx": props.get("default_generation_settings", {}).get("n_ctx"),
        "weights_sha256": file_sha256(Path(path)) if path and Path(path).is_file() else None,
    }
    found = differences({k: pin[k] for k in served}, served, "model")
    if found:
        raise FrozenError("the served model is not the frozen one:\n  " + "\n  ".join(found))
    return {**served, "model_path": path}


def read_statement(client: LLMClient, doc_id: str, text: str) -> ExtractionRecord:
    """The study's extraction: first answer, then at most one repair turn (protocol §6.6)."""
    name, path = client.model_info()
    return client.extract_with_repair(
        doc_id=doc_id,
        text=text,
        prompt=STATEMENT_V2,
        repair=REPAIR_V1,
        verify=evidence_problems,
        max_repairs=MAX_REPAIRS,
        schema=StatementExtraction,
        schema_version=SCHEMA_VERSION,
        decoding=Decoding(),
        model=name,
        model_path=path,
    )


def scored_answer(record: ExtractionRecord) -> tuple[StatementExtraction | None, str]:
    """The answer whose values are used: the first one, or the repaired one when the first does
    not follow the schema (the rule of ``extract_eval.load_reader``)."""
    if record.rejected:
        try:
            first = StatementExtraction.model_validate_json(record.rejected[0].raw_output)
            return first, "first answer"
        except ValidationError:
            if record.output is None:
                return None, "no valid answer"
            return StatementExtraction.model_validate(record.output), "repaired (first invalid)"
    if record.output is None:
        return None, "no valid answer"
    return StatementExtraction.model_validate(record.output), "first answer"


def stances(extraction: StatementExtraction | None) -> dict[str, int | None]:
    if extraction is None:
        return {}
    return {f: getattr(extraction, f).value for f in STANCE_FIELDS}


Reader = Callable[[str, str], ExtractionRecord]


def check_canaries(read: Reader, path: Path = CANARIES) -> list[str]:
    """Rescore the canaries; every stance value must be the stored one."""
    done, wrong = [], []
    for c in json.loads(path.read_text("utf-8")):
        got = stances(scored_answer(read(c["doc_id"], c["text"]))[0])
        if got != c["stances"]:
            wrong.append(f"{c['doc_id']}: stored {c['stances']}, now {got}")
        done.append(str(c["doc_id"]))
    if wrong:
        raise FrozenError("the model no longer reads as it did:\n  " + "\n  ".join(wrong))
    return done


# --- Baselines and the prediction -----------------------------------------------------------


def baseline_scores(doc: Document, data_dir: Path, *, device: str | None = "cpu") -> pd.Series:
    """LM and FinBERT net negative, as ``events.py`` computes them."""
    with Fetcher(data_dir / "raw") as fetcher:
        lm = lm_score(doc.text, fetch_lm_dictionary(fetcher))
    classify = load_hf_classifier(FINBERT, data_dir / "raw" / "huggingface", device=device)
    probs = score_document(doc, FINBERT, classify).mean_probs
    return pd.Series(
        {
            "lm_net_negative": lm.net_negative,
            "finbert_net_negative": probs["negative"] - probs["positive"],
        }
    )


@dataclass(frozen=True)
class Forecast:
    """A forecast of the 30-minute 2-year change, linear in MP1, which is known only later:
    ``at_zero + mp1_slope * MP1``, in bp."""

    at_zero: float
    mp1_slope: float

    def at(self, mp1_bp: float) -> float:
        return self.at_zero + self.mp1_slope * mp1_bp


def forecast(coefficients: dict[str, float], values: dict[str, float]) -> Forecast:
    fixed = [c * values[k] for k, c in coefficients.items() if k not in ("const", CONTROL)]
    return Forecast(coefficients["const"] + sum(fixed), coefficients[CONTROL])


def build_prediction(
    manifest: Manifest,
    doc: Document,
    record: ExtractionRecord,
    baselines: pd.Series,
    *,
    meeting: date,
    now: datetime,
) -> dict[str, Any]:
    extraction, source = scored_answer(record)
    tone = None if extraction is None else tone_score(extraction)
    out: dict[str, Any] = {
        "created_at": now.isoformat(),
        "meeting": meeting.isoformat(),
        "counts": meeting.isoformat() in manifest["meetings"],
        "statement": {
            "doc_id": doc.doc_id,
            "url": doc.url,
            "release_date": doc.release_date.isoformat(),
            "release_time_et": None if doc.release_time_et is None else str(doc.release_time_et),
            "raw_sha256": doc.raw_sha256,
            "text_sha256": text_sha256(doc.text),
            "text": doc.text,
        },
        "reading": {
            "tone": tone,
            "stances": stances(extraction),
            "values_from": source,
            "evidence_not_verbatim": []
            if extraction is None
            else evidence_not_in_text(extraction, doc.text),
            "first_answer": record.rejected[0].raw_output if record.rejected else record.raw_output,
            "final_answer": record.raw_output,
        },
        "baselines": {k: float(baselines[k]) for k in BASELINES},
        "prediction": None,
    }
    if tone is not None:
        values = {SCORE: tone, **out["baselines"]}
        reg = manifest["regression"]
        full = forecast(reg["full"]["coefficients"], values)
        base = forecast(reg["baseline"]["coefficients"], values)
        half = 1.96 * reg["press_conference_residual_sd_bp"]
        out["prediction"] = {
            "unit": "bp, 30-minute change of the 2-year yield",
            "full": {"at_mp1_zero": full.at_zero, "mp1_slope": full.mp1_slope},
            "baseline": {"at_mp1_zero": base.at_zero, "mp1_slope": base.mp1_slope},
            "tone_effect_at_mp1_zero": full.at_zero - base.at_zero,
            "tone_contribution_vs_sample_mean": reg["full"]["coefficients"][SCORE]
            * (tone - reg["means"][SCORE]),
            "interval95_at_mp1_zero": [full.at_zero - half, full.at_zero + half],
        }
    return out


def fetch_statement(url: str, meeting: date, data_dir: Path) -> Document:
    # Fetched again even when cached: the page scored must be the page as it stands.
    with Fetcher(data_dir / "raw") as fetcher:
        body, rec = fetcher.get(url, refresh=True)
    return as_document(body, url, rec.sha256, meeting)


def as_document(body: bytes, url: str, sha256: str, meeting: date) -> Document:
    parsed = parse_statement(body)
    return Document(
        doc_id=f"fomc-statement-{parsed.release_date:%Y%m%d}",
        corpus="fomc",
        doc_type="statement",
        event_date=meeting,
        release_date=parsed.release_date,
        release_time_et=parsed.release_time_et,
        release_time_source="document" if parsed.release_time_et else "none",
        unscheduled=False,
        url=url,
        raw_sha256=sha256,
        title=parsed.title,
        text=parsed.text,
    )


# --- Evaluation -----------------------------------------------------------------------------


@dataclass(frozen=True)
class Verdict:
    """λ, the share of the frozen tone effect that the new meetings show: 1 if the full model is
    right, 0 if the tone adds nothing to the baseline model."""

    n: int
    share: float
    se: float
    p_one_sided: float  # of λ = 0 against λ > 0
    r2_gain: float  # 1 - SSE(full) / SSE(baseline)

    @property
    def interval95(self) -> tuple[float, float]:
        return self.share - 1.96 * self.se, self.share + 1.96 * self.se

    @property
    def reading(self) -> str:
        lo, hi = self.interval95
        zero, one = lo <= 0 <= hi, lo <= 1 <= hi
        if zero and one:
            return "uninformative: the interval holds both 'no effect' and the frozen effect"
        if one:
            return "supports the frozen effect: 0 is outside the interval, 1 inside"
        if zero:
            return "against the frozen effect: 1 is outside the interval, 0 inside"
        return "neither value fits: the interval holds neither 0 nor 1"


def judge(y: Sequence[float], full: Sequence[float], base: Sequence[float], sd: float) -> Verdict:
    """Regress the baseline model's error on the frozen tone effect, without a constant and with
    the residual standard deviation ``sd`` of the study: eight points cannot estimate one."""
    from statistics import NormalDist

    error = np.asarray(y, float) - np.asarray(base, float)
    effect = np.asarray(full, float) - np.asarray(base, float)
    power = float(effect @ effect)
    share, se = float(effect @ error) / power, sd / power**0.5
    gain = 1 - float(((error - effect) ** 2).sum() / (error**2).sum())
    return Verdict(len(error), share, se, 1 - NormalDist().cdf(share / se), gain)


def evaluate(
    manifest: Manifest, predictions: Sequence[dict[str, Any]], market: pd.DataFrame
) -> tuple[pd.DataFrame, Verdict | None]:
    """One row per frozen meeting, and the verdict on those that have everything."""
    by_day = market.assign(day=market["release_date"].astype(str)).set_index("day")
    made = {p["meeting"]: p for p in predictions if p["counts"]}
    rows = []
    for meeting in manifest["meetings"]:
        p = made.get(meeting)
        row: dict[str, Any] = {"meeting": meeting, "status": "ok"}
        day = None if p is None else p["statement"]["release_date"]
        if p is None:
            row["status"] = "no prediction"
        elif p["prediction"] is None:
            row["status"] = "statement not scored"
        elif day not in by_day.index:
            row["status"] = "not in USMPD"
        else:
            m = by_day.loc[day]
            mp1 = m[CONTROL] if pd.notna(m[CONTROL]) else m["MP1_recomputed_bp"]
            f, b = (
                Forecast(p["prediction"][k]["at_mp1_zero"], p["prediction"][k]["mp1_slope"])
                for k in ("full", "baseline")
            )
            row |= {"tone": p["reading"]["tone"], "mp1": mp1, "y": m[OUTCOME]}
            row |= {"full": f.at(mp1), "baseline": b.at(mp1)}
            if pd.isna(m[OUTCOME]) or pd.isna(mp1):
                row["status"] = "missing in USMPD"
        rows.append(row)
    table = pd.DataFrame(rows)
    ok = table[table["status"] == "ok"]
    if ok.empty:
        return table, None
    sd = manifest["regression"]["press_conference_residual_sd_bp"]
    return table, judge(list(ok["y"]), list(ok["full"]), list(ok["baseline"]), sd)


# --- Building the manifest, and the power of the test ---------------------------------------


def regression_pins(table: pd.DataFrame, press_days: set[str]) -> dict[str, Any]:
    """The primary regression of the study and its baseline, at full precision."""
    sample = primary_sample(table)

    def ols(regressors: list[str]) -> Any:
        return sm.OLS(sample[OUTCOME], sm.add_constant(sample[regressors])).fit()

    controls = [CONTROL, *BASELINES]
    full, base = ols([SCORE, *controls]), ols(controls)
    held = sample["release_date"].astype(str).isin(press_days)
    return {
        "n": len(sample),
        "first": str(sample["release_date"].min()),
        "last": str(sample["release_date"].max()),
        "outcome": OUTCOME,
        "full": {"coefficients": {k: float(v) for k, v in full.params.items()}},
        "baseline": {"coefficients": {k: float(v) for k, v in base.params.items()}},
        "means": {k: float(sample[k].mean()) for k in [SCORE, *controls]},
        "sds": {k: float(sample[k].std(ddof=1)) for k in [SCORE, *controls]},
        "residual_sd_bp": float(full.resid.std(ddof=5)),
        "press_conference_residual_sd_bp": float(full.resid[held].std(ddof=1)),
        "press_conference_n": int(held.sum()),
    }


def simulate_power(
    manifest: Manifest, table: pd.DataFrame, press_days: set[str], *, n: int, reps: int = 20000
) -> dict[str, float]:
    """What ``n`` meetings can show. Each draw takes ``n`` statements of 2023-2026 (their tone and
    controls) and ``n`` residuals of press conference days, with replacement; the truth is the
    frozen full model (λ = 1) or the baseline (λ = 0)."""
    rng = np.random.default_rng(20270127)
    reg = manifest["regression"]
    sample = primary_sample(table).reset_index(drop=True)
    days = sample["release_date"].astype(str)

    def predict(which: str) -> Any:
        c = reg[which]["coefficients"]
        return c["const"] + sum(v * sample[k] for k, v in c.items() if k != "const")

    full, base = predict("full"), predict("baseline")
    resid = (sample[OUTCOME] - full)[days.isin(press_days)].to_numpy()
    resid = resid - resid.mean()
    effect = (full - base)[days >= "2023"].to_numpy()
    sd = reg["press_conference_residual_sd_bp"]
    g = rng.choice(effect, (reps, n))
    e = rng.choice(resid, (reps, n))
    size = np.sqrt((g**2).sum(1))
    noise = (g * e).sum(1) / size**2
    se = sd / size
    out = {"n": float(n), "median_se_of_share": float(np.median(se))}
    for name, truth in (("if_frozen_effect", 1.0), ("if_no_effect", 0.0)):
        share = truth + noise
        lo, hi = share - 1.96 * se, share + 1.96 * se
        zero, one = (lo <= 0) & (hi >= 0), (lo <= 1) & (hi >= 1)
        out[f"{name}: rejects 0, one-sided 5%"] = float((share / se > 1.645).mean())
        out[f"{name}: uninformative"] = float((zero & one).mean())
        out[f"{name}: supports"] = float((one & ~zero).mean())
        out[f"{name}: against"] = float((zero & ~one).mean())
        out[f"{name}: tone model has the lower error"] = float((share > 0.5).mean())
    return out


def pick_canaries(table: pd.DataFrame) -> list[str]:
    """The last statement, the most dovish, the most hawkish and the longest of the sample (the
    latest one when tied)."""
    s = primary_sample(table).sort_values("release_date")
    picks = [
        s.iloc[-1],
        s[s[SCORE] == s[SCORE].min()].iloc[-1],
        s[s[SCORE] == s[SCORE].max()].iloc[-1],
        s[s["lm_n_tokens"] == s["lm_n_tokens"].max()].iloc[-1],
    ]
    return list(dict.fromkeys(str(p["doc_id"]) for p in picks))


def freeze(model: dict[str, Any], meetings: dict[str, Any]) -> None:
    """Write the manifest and the canaries, once, from the study's data."""
    from text_signals.sources.fomc.extract import cache_path
    from text_signals.sources.fomc.study import PRESS_CONFERENCES

    if MANIFEST.exists():
        raise FrozenError(f"{MANIFEST} exists: a new freeze is a new version, not an overwrite")
    table = pd.read_csv(STUDY_TABLE)
    stored = stored_records()
    texts = statement_texts()
    canaries = [
        {
            "doc_id": d,
            "text": texts[d]["text"],
            "stances": stances(scored_answer(stored[d])[0]),
        }
        for d in pick_canaries(table)
    ]
    ROOT.mkdir(parents=True, exist_ok=True)
    CANARIES.write_text(json.dumps(canaries, indent=1, ensure_ascii=False) + "\n", "utf-8")
    study_commit = subprocess.run(
        ["git", "log", "-1", "--format=%H", "origin/main"], capture_output=True, check=True
    )
    manifest = {
        "version": TAG,
        "study_commit": study_commit.stdout.decode().strip(),
        "meetings": meetings,
        "model": {"served_name": MODEL_NAME, **model},
        "pins": text_pins(),
        "canaries_sha256": file_sha256(CANARIES),
        "regression": regression_pins(table, press_conference_days()),
        "estimated_from": {
            str(p): file_sha256(p) for p in (STUDY_TABLE, PRESS_CONFERENCES, cache_path(MODEL_NAME))
        },
    }
    MANIFEST.write_text(json.dumps(manifest, indent=1) + "\n", "utf-8")


# --- Past statements ------------------------------------------------------------------------


def statement_texts() -> dict[str, dict[str, Any]]:
    docs = (json.loads(x) for x in STATEMENTS.read_text("utf-8").splitlines() if x)
    return {d["doc_id"]: d for d in docs}


def stored_records() -> dict[str, ExtractionRecord]:
    """The study's records, by document: the run that gave the published scores."""
    from text_signals.llm import read_cache
    from text_signals.sources.fomc.extract import cache_path

    wanted = (STATEMENT_V2.version, SCHEMA_VERSION, repair_procedure(MAX_REPAIRS, REPAIR_V1))
    return {
        r.doc_id: r
        for r in read_cache(cache_path(MODEL_NAME)).values()
        if (r.prompt_version, r.schema_version, r.procedure) == wanted
    }


def reproduce(
    manifest: Manifest, doc_ids: Sequence[str], read: Reader, data_dir: Path, *, baselines: bool
) -> pd.DataFrame:
    """Run the prediction path on past statements next to the stored scores."""
    table = pd.read_csv(STUDY_TABLE).set_index("doc_id")
    texts, stored = statement_texts(), stored_records()
    reg = manifest["regression"]["full"]["coefficients"]
    rows = []
    for doc_id in doc_ids:
        doc, old = Document.model_validate(texts[doc_id]), pd.Series(table.loc[doc_id])
        record = read(doc_id, doc.text)
        base = baseline_scores(doc, data_dir) if baselines else pd.Series(old[list(BASELINES)])
        p = build_prediction(
            manifest, doc, record, base, meeting=doc.release_date, now=datetime.now(UTC)
        )
        tone, was = p["reading"]["tone"], old[SCORE]
        before = scored_answer(stored[doc_id])[0]
        want: Forecast | None
        want = None if pd.isna(was) else forecast(reg, {k: old[k] for k in (SCORE, *BASELINES)})
        rows.append(
            {
                "doc_id": doc_id,
                "tone": tone,
                "stored_tone": was,
                "same_stances": p["reading"]["stances"] == stances(before),
                "same_answer": record.raw_output == stored[doc_id].raw_output,
                "max_baseline_gap": max(abs(float(base[k]) - float(old[k])) for k in BASELINES),
                "prediction_gap_bp": None
                if want is None or p["prediction"] is None
                else abs(p["prediction"]["full"]["at_mp1_zero"] - want.at_zero),
            }
        )
    frame = pd.DataFrame(rows)
    frame["ok"] = (
        frame["same_stances"]
        & (
            (frame["tone"] == frame["stored_tone"])
            | (frame["tone"].isna() & frame["stored_tone"].isna())
        )
        & (frame["max_baseline_gap"] <= SCORE_TOLERANCE)
    )
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("predict", help="score a new statement and write its prediction")
    p.add_argument("--date", type=date.fromisoformat, required=True, help="release date")
    p.add_argument("--meeting", type=date.fromisoformat, help="frozen meeting date, if moved")
    p.add_argument("--url", help="statement page, when it is not at the usual address")
    p.add_argument("--rehearsal", action="store_true", help="before the freeze; never counts")
    sub.add_parser("check", help="verify everything pinned, the served model included")
    r = sub.add_parser("reproduce", help="past statements against the stored scores")
    r.add_argument("--last", type=int, default=0, help="only the last N statements")
    r.add_argument("--sample", type=int, default=0, help="N statements spread over the sample")
    r.add_argument("--stored", action="store_true", help="stored answers, no model")
    r.add_argument("--baselines", action="store_true", help="rescore LM and FinBERT too")
    sub.add_parser("evaluate", help="the verdict, once USMPD has the meetings")
    sub.add_parser("power", help="what eight meetings can show")
    args = parser.parse_args()

    manifest = load_manifest()
    try:
        check_pins(manifest)
        client = LLMClient(args.base_url)

        def read(doc_id: str, text: str) -> ExtractionRecord:
            return read_statement(client, doc_id, text)

        if args.cmd == "check":
            print(json.dumps(check_server(manifest, args.base_url), indent=1))
            print("canaries reproduced:", ", ".join(check_canaries(read)))
        elif args.cmd == "predict":
            commit = None if args.rehearsal else check_tag()
            meeting = args.meeting or args.date
            out = REHEARSALS if args.rehearsal else PREDICTIONS
            target = out / f"{meeting.isoformat()}.json"
            if target.exists():
                raise FrozenError(f"{target} exists: a prediction is written once")
            served = check_server(manifest, args.base_url)
            url = args.url or STATEMENT_URL.format(args.date)
            doc = fetch_statement(url, meeting, args.data_dir)
            if doc.release_date != args.date:
                raise FrozenError(f"{url} was released on {doc.release_date}, not {args.date}")
            canaries = check_canaries(read)
            record = read(doc.doc_id, doc.text)
            prediction = build_prediction(
                manifest,
                doc,
                record,
                baseline_scores(doc, args.data_dir),
                meeting=meeting,
                now=datetime.now(UTC),
            )
            prediction["counts"] = prediction["counts"] and not args.rehearsal
            prediction["frozen"] = {
                "tag": None if args.rehearsal else TAG,
                "commit": commit,
                "manifest_sha256": sha256_bytes(MANIFEST.read_bytes()),
                "served": served,
                "canaries": canaries,
            }
            out.mkdir(parents=True, exist_ok=True)
            with target.open("x", encoding="utf-8") as fh:
                fh.write(json.dumps(prediction, indent=1, ensure_ascii=False) + "\n")
            print(
                json.dumps(prediction["reading"]["stances"]), "tone", prediction["reading"]["tone"]
            )
            print(json.dumps(prediction["prediction"], indent=1))
            print(f"written to {target}: commit and push it now, the push is the public timestamp")
        elif args.cmd == "reproduce":
            stored = stored_records()
            ids = [str(d) for d in pd.read_csv(STUDY_TABLE)["doc_id"]]
            if args.last:
                ids = ids[-args.last :]
            if args.sample:
                ids = [
                    ids[i] for i in np.linspace(0, len(ids) - 1, args.sample).round().astype(int)
                ]
            if not args.stored:
                check_server(manifest, args.base_url)
            frame = reproduce(
                manifest,
                ids,
                (lambda d, _: stored[d]) if args.stored else read,
                args.data_dir,
                baselines=args.baselines,
            )
            print(frame.to_string(index=False))
            print(f"{int(frame['ok'].sum())} of {len(frame)} reproduce the stored scores")
            raise SystemExit(0 if frame["ok"].all() else 1)
        elif args.cmd == "evaluate":
            check_tag()
            with Fetcher(args.data_dir / "raw") as fetcher:
                usmpd, rec = fetch_usmpd(fetcher, refresh=True)
            found = [json.loads(f.read_text("utf-8")) for f in sorted(PREDICTIONS.glob("*.json"))]
            table, verdict = evaluate(manifest, found, statement_changes(usmpd))
            print(f"USMPD version {usmpd.version}, sha256 {rec.sha256}\n{table.to_string()}")
            if verdict is not None:
                lo, hi = verdict.interval95
                print(
                    f"n = {verdict.n}; share of the frozen tone effect {verdict.share:.2f} "
                    f"[{lo:.2f}, {hi:.2f}], one-sided p of 0: {verdict.p_one_sided:.3f}; "
                    f"R2 gain over the baseline {verdict.r2_gain:+.3f}\n{verdict.reading}"
                )
        else:
            table = pd.read_csv(STUDY_TABLE)
            for n in (8, 16, 40, 80, 160, 320, 640):
                print(json.dumps(simulate_power(manifest, table, press_conference_days(), n=n)))
    except FrozenError as exc:
        raise SystemExit(f"REFUSED: {exc}") from exc


if __name__ == "__main__":
    main()
