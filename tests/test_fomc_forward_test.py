import copy
import json
import subprocess
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from text_signals.documents import Document
from text_signals.llm import Attempt, Decoding, ExtractionRecord
from text_signals.sources.fomc import forward_test as ft

EMPTY = {"value": None, "evidence": None}
MANIFEST = ft.load_manifest()


def _answer(guidance: int | None, inflation: int | None) -> dict[str, Any]:
    def stance(v: int | None) -> dict[str, Any]:
        return EMPTY if v is None else {"value": v, "evidence": "x"}

    return {
        "policy_action": {"value": "hold", "change_bp": 0, "evidence": "x"},
        "forward_guidance": stance(guidance),
        "inflation_assessment": stance(inflation),
        "labor_market_assessment": EMPTY,
        "growth_assessment": EMPTY,
        "balance_sheet": EMPTY,
        "risk_balance": EMPTY,
        "dissents": [],
    }


def _record(answer: dict[str, Any] | None, rejected: list[str] | None = None) -> ExtractionRecord:
    return ExtractionRecord(
        doc_id="d",
        text_sha256="s",
        model="phi-4",
        model_path="/m.gguf",
        prompt_version="p",
        schema_version="v",
        decoding=Decoding(),
        created_at=datetime(2027, 1, 27, tzinfo=UTC),
        latency_s=1.0,
        prompt_tokens=1,
        completion_tokens=1,
        raw_output="{}" if answer is None else json.dumps(answer),
        output=answer,
        error="bad" if answer is None else None,
        rejected=[
            Attempt(raw_output=r, problems=["p"], latency_s=1, prompt_tokens=1, completion_tokens=1)
            for r in rejected or []
        ],
    )


DOC = Document(
    doc_id="fomc-statement-20270127",
    corpus="fomc",
    doc_type="statement",
    event_date=date(2027, 1, 27),
    release_date=date(2027, 1, 27),
    release_time_et=None,
    release_time_source="none",
    unscheduled=False,
    url="u",
    raw_sha256="r",
    title="t",
    text="x",
)
BASE = pd.Series({"lm_net_negative": 0.01, "finbert_net_negative": -0.2})


def _prediction(record: ExtractionRecord, meeting: date = date(2027, 1, 27)) -> dict[str, Any]:
    now = datetime(2027, 1, 27, 19, 5, tzinfo=UTC)
    return ft.build_prediction(MANIFEST, DOC, record, BASE, meeting=meeting, now=now)


def test_the_manifest_is_the_one_of_this_code_until_the_tag_exists() -> None:
    tags = subprocess.run(["git", "tag", "-l", ft.TAG], capture_output=True, check=False).stdout
    if tags.strip():
        pytest.skip("frozen: predictions run from the tag, later code may differ")
    ft.check_pins(MANIFEST)


def test_the_eight_meetings_of_2027() -> None:
    assert len(MANIFEST["meetings"]) == 8
    assert min(MANIFEST["meetings"]) == "2027-01-27" and max(MANIFEST["meetings"]) == "2027-11-17"


def test_a_changed_pin_is_refused_and_named() -> None:
    for path in (("prompt", "sha256"), ("schema", "version"), ("decoding", "seed")):
        changed = copy.deepcopy(MANIFEST)
        changed["pins"][path[0]][path[1]] = "other"
        with pytest.raises(ft.FrozenError, match=rf"{path[0]}\.{path[1]}"):
            ft.check_pins(changed)


def test_changed_canaries_are_refused(tmp_path: Path) -> None:
    copy_ = tmp_path / "canaries.json"
    copy_.write_text(ft.CANARIES.read_text("utf-8") + " ", "utf-8")
    with pytest.raises(ft.FrozenError, match="canaries"):
        ft.check_pins(MANIFEST, copy_)


def test_no_prediction_counts_without_the_tag(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ft, "TAG", "a-tag-that-does-not-exist")
    with pytest.raises(ft.FrozenError, match="not in this clone"):
        ft.check_tag()


def test_one_different_stance_on_a_canary_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "canaries.json"
    stored = ft.stances(ft.scored_answer(_record(_answer(1, -1)))[0])
    path.write_text(json.dumps([{"doc_id": "c", "text": "x", "stances": stored}]))
    assert ft.check_canaries(lambda d, t: _record(_answer(1, -1)), path) == ["c"]
    with pytest.raises(ft.FrozenError, match="no longer reads"):
        ft.check_canaries(lambda d, t: _record(_answer(1, 0)), path)


def test_the_first_valid_answer_is_scored() -> None:
    first, second = _answer(2, None), _answer(-2, None)
    ext, source = ft.scored_answer(_record(second, [json.dumps(first)]))
    assert ext is not None and ext.forward_guidance.value == 2 and source == "first answer"
    ext, source = ft.scored_answer(_record(second, ["not json"]))
    assert ext is not None and ext.forward_guidance.value == -2 and source.startswith("repaired")
    assert ft.scored_answer(_record(None, ["not json"])) == (None, "no valid answer")


def test_the_prediction_is_the_frozen_regression() -> None:
    p = _prediction(_record(_answer(1, 0)))
    c = MANIFEST["regression"]["full"]["coefficients"]
    want = c["const"] + 0.5 * c["llm_tone"] + 0.01 * c["lm_net_negative"]
    want += -0.2 * c["finbert_net_negative"]
    assert p["counts"] and p["reading"]["tone"] == 0.5
    assert p["prediction"]["full"]["at_mp1_zero"] == pytest.approx(want)
    assert p["prediction"]["full"]["mp1_slope"] == c["MP1_bp"]
    assert not _prediction(_record(_answer(1, 0)), date(2027, 2, 3))["counts"]
    assert _prediction(_record(_answer(None, None)))["prediction"] is None


def test_judge_finds_the_share_of_the_effect() -> None:
    base = np.array([0.0, 1.0, -1.0, 2.0])
    effect = np.array([1.0, -2.0, 0.5, 1.5])
    v = ft.judge(list(base + effect), list(base + effect), list(base), sd=0.1)
    assert v.share == pytest.approx(1.0) and v.reading.startswith("supports")
    assert v.r2_gain == pytest.approx(1.0)
    v = ft.judge(list(base), list(base + effect), list(base), sd=0.1)
    assert v.share == pytest.approx(0.0) and v.reading.startswith("against")
    v = ft.judge(list(base), list(base + effect), list(base), sd=5.0)
    assert v.reading.startswith("uninformative")
    assert v.se == pytest.approx(5.0 / np.sqrt((effect**2).sum()))


def test_evaluate_keeps_every_meeting_in_the_table() -> None:
    p = _prediction(_record(_answer(1, 1)))
    market = pd.DataFrame(
        {
            "release_date": [date(2027, 1, 27)],
            "d_UST2Y_30m_bp": [2.0],
            "MP1_bp": [np.nan],
            "MP1_recomputed_bp": [1.0],
        }
    )
    table, verdict = ft.evaluate(MANIFEST, [p], market)
    assert list(table["status"]) == ["ok"] + ["no prediction"] * 7
    assert verdict is not None and verdict.n == 1
    row = table.iloc[0]
    slope = p["prediction"]["full"]["mp1_slope"]
    assert row["full"] == pytest.approx(p["prediction"]["full"]["at_mp1_zero"] + slope)
    table, verdict = ft.evaluate(MANIFEST, [p], market.iloc[:0])
    assert table["status"][0] == "not in USMPD" and verdict is None
