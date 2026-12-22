# Forward test of the FOMC tone model on the eight meetings of 2027

*Written on 22 December 2026, before any of these meetings. **Status: proposed.** It is frozen when
the maintainer puts the tag `fomc-2027-forward-test-v1` on the commit that holds this file; the
command refuses to write a prediction that counts before that.*

The [study](fomc.md) found that a statement read one standard deviation more hawkish comes with a
2-year yield **1.03 bp** higher in the 30 minutes around its release (HAC p = 0.004, 243 statements,
1994 to October 2026). The specification was fixed before the scores met the market, but the model
had read the history of most of those statements. The eight scheduled meetings of 2027 are the first
data that neither the model nor its author can have seen.

**What to expect: probably nothing conclusive.** If the published effect is exactly right, this test
finds it with a probability of 15%. §6 says why the test is worth running anyway, and what its
result may and may not be used to say.

## 1. What is frozen

Everything is in [`forward/fomc-2027/frozen.json`](../../forward/fomc-2027/frozen.json) (the
manifest), written by code from the study's data. The numbers below are copies.

| Item | Frozen value |
|---|---|
| Study | commit `8c5627c9b7aed24d1c97b539b899fe5c9cacd420` |
| Code | sha256 of the nine source files that make a prediction or judge it, `forward_test.py` included |
| Model weights | `phi-4-Q8_0.gguf`, sha256 `f68df5d3a22a01ea9ec547741f42ee7fedbf949bf42ef526fb1944fa0cfaa110`, from `microsoft/phi-4-gguf` at revision `6edc2ef6664b739a8e11e62f2672ff6afe0c15ac` |
| Server | `llama-server` build `b1-7339054` (llama.cpp commit `7339054`), context 16,384 |
| Prompt | `fomc-statement-prompt-v2`, sha256 of its text; repair message `fomc-repair-v1`, at most one turn |
| Schema | `fomc-statement-v1`, sha256 of its JSON schema |
| Decoding | temperature 0, seed 0, at most 2,048 tokens |
| Score | equal-weight mean of the five stance fields that are filled, from the first answer; from the repaired answer only when the first does not follow the schema (the study's rule) |
| Dictionary control | Loughran–McDonald 1993–2025, sha256 `e2d13286…4859d` |
| Encoder control | FinBERT, revision `0bc2ac10…4f031`, weights sha256 `e5897858…a9f00` |
| Coefficients, means, standard deviations | below |

| | Constant | `llm_tone` | `MP1_bp` | `lm_net_negative` | `finbert_net_negative` |
|---|---|---|---|---|---|
| Full model | −0.2113 | 1.3813 | 0.3070 | −34.046 | −0.0211 |
| Baseline model (no tone) | −0.4771 | – | 0.3274 | −34.704 | −2.3344 |
| Mean in the sample | – | 0.0154 | −1.0044 | −0.00044 | −0.1328 |
| Standard deviation | – | 0.7437 | 6.8785 | 0.01139 | 0.2045 |

The full model is the primary regression of the study, on its 243 statements. The baseline is the
same regression without the tone. Neither is estimated again during the test. The scores enter in
their own units: no standardisation is applied, and the standard deviations only serve to say
"per standard deviation" (1.3813 × 0.7437 = 1.03 bp).

The residual standard deviation used to judge the test is **4.46 bp**: that of the full model on the
study's 96 press conference days, since every meeting now has one.

The statement of 9 December 2026 is in neither sample. It came out after the study's last
statement and before this freeze, so it is not used, and its market move was not looked at. It
served as a rehearsal of the command (§7).

## 2. The prediction rule

For each meeting, once the statement is out:

```bash
git worktree add ../fomc-2027 fomc-2027-forward-test-v1   # once; run from the frozen code
uv run python -m text_signals.sources.fomc.forward_test predict --date 2027-01-27
```

1. The command checks that the manifest is the tag's and that every pinned item is unchanged. It
   hashes the weights file that the server says it loaded.
2. It rescores four past statements (the *canaries*: the last of the sample, the most dovish, the
   most hawkish and the longest) through the same server. Every stance value must be the stored one.
   This catches what no hash can see: a driver, a flag, a fault.
3. It fetches the statement from the Federal Reserve's website, reads it once, and writes
   `forward/fomc-2027/predictions/<meeting>.json` with the time, the text, the answer and the
   scores. It never overwrites a file.

Any difference stops it with `REFUSED` and the name of what changed. A refusal is repaired by
restoring the frozen item, never by editing the manifest.

The prediction, in bp, for the 30-minute change of the 2-year yield:

    full     = −0.2113 + 1.3813 · tone − 34.046 · LM − 0.0211 · FinBERT + 0.3070 · MP1
    baseline = −0.4771                 − 34.704 · LM − 2.3344 · FinBERT + 0.3274 · MP1

**MP1**, the surprise in the rate decision, is not known when the statement comes out: it is
published with the outcome. The file therefore holds each forecast as a constant and a slope on
MP1. This is a test of the tone's effect *given* the decision surprise, as in the study, and not a
forecast one could have traded on.

**The timestamp.** The file states its own time, which proves nothing. The public proof is the push
to GitHub, to be made at once and in any case before the outcome is downloaded. A late prediction
still counts and is marked late in the report: the reading is a fixed function of the text, so
lateness cannot change it, whereas dropping late meetings would let someone choose the sample.

## 3. The outcome and its source

The outcome is `UST2Y` in the sheet *Statements* of the San Francisco Fed's
[U.S. Monetary Policy Event-Study Database](https://www.frbsf.org/research-and-insights/data-and-indicators/us-monetary-policy-event-study-database/)
(USMPD), × 100: the change of the 2-year Treasury yield from 10 minutes before the statement to 20
minutes after it, computed by its authors from LSEG ticks. MP1 comes from the same row. This is the
study's source, unchanged.

The values used are those of the **first version of the file that has all eight meetings** (or of
the one online at the deadline of §4). `evaluate` downloads it and prints its version and sha256,
which are published with the verdict. Later revisions are reported next to it and do not change it.

## 4. When something is late or missing

USMPD has been quick: the version of 30 October 2026 had the meeting of the 28th, and the file was
updated on 10 December 2026, the day after the last meeting.

| Case | Rule |
|---|---|
| USMPD is late | Wait. The verdict is computed when all eight are there, or on **31 March 2028**, whichever comes first |
| A meeting is still not in USMPD on that date, or has no `UST2Y` | It is missing. The test is judged on the others and its number of points is stated. **No substitute**: the study found no effect on the daily change, so another source would be another test |
| `MP1` is empty but the futures changes are there | MP1 is recomputed from FF1 and FF2, which matches USMPD on every past statement (study, §3.4) |
| USMPD changes its definition of the window, or stops | The meetings published before the change count; the test stops there and says so |
| The Fed moves a meeting | It keeps its place: `--meeting <frozen date> --date <release date>` |
| The Fed cancels a meeting | It is missing |
| An unscheduled statement | It is scored and reported, and does not count |
| The model gives no valid answer, or fills no stance field | The meeting is missing, as the five such statements of the study |
| The page does not parse, or is at another address | `--url`; if the parser itself fails, the meeting waits for a fix published as an amendment (§8) |

## 5. How the eight points are judged

**One primary statistic.** For each meeting, the frozen models differ by the *tone effect*
g = full − baseline, and the baseline misses by e = outcome − baseline. Then

    λ = Σ g·e / Σ g²,   with standard error 4.46 / √(Σ g²)

is the share of the frozen tone effect that the new meetings show: 1 if the full model is right, 0
if the tone adds nothing. The standard error uses the study's residual deviation, because eight
points cannot estimate one. The words are fixed now:

| 95% interval of λ | What will be written |
|---|---|
| holds 0 and 1 | **Uninformative.** The meetings do not distinguish the published effect from none |
| holds 1, not 0 | Supports the frozen effect |
| holds 0, not 1 | Against the frozen effect: the study's estimate is too high for 2027 |
| holds neither | Neither value fits; described without a conclusion |

`forward_test evaluate` prints it, with the table of the eight meetings. Reported next to it, and
never in its place: the one-sided p-value of λ = 0, the R² gain over the baseline, the eight points
one by one, and the primary regression of the study estimated again on all statements.

**No interim verdict.** The points are published as they come. λ is not commented on before the end.

## 6. What eight points can show

Simulated by `forward_test power`: 20,000 draws of eight statements, with the tones and controls of
2023–2026 and the residuals of press conference days.

| Number of meetings | Rejects "no effect" (one-sided 5%) if the frozen effect is true | "Uninformative" if the frozen effect is true | "Uninformative" if there is no effect |
|---|---|---|---|
| **8 (2027)** | **15%** | **88%** | **89%** |
| 16 | 22% | 83% | 84% |
| 40 | 39% | 70% | 69% |
| 80 | 62% | 48% | 48% |
| 160 | 87% | 18% | 19% |

Reasons: the effect is about 1 bp against 4.5 bp of noise, and since 2023 the tone of statements
has varied less than half as much as over the whole sample (standard deviation 0.32 against 0.74).
An 80% chance of detection takes about 130 meetings, or 16 years.

It follows that:

- **failing to reject "no effect" will mean very little**: it is the likely outcome either way;
- a significant result will be weak evidence too: it happens 15% of the time if the effect is real
  and 5% if it is not, odds of 3 to 1;
- the full model has the lower squared error 63% of the time if it is right, and 38% if the tone is
  useless: "it beat the baseline in 2027" is close to a coin toss;
- the study itself measured a smaller effect on press conference days (+0.48 bp per standard
  deviation, not significant), so the true chances are likely lower than those above.

The test is worth its small cost for other reasons. It shows that the pipeline works on text the
model cannot have seen. It fixes the claim in public, before the fact, in a form that cannot be
adjusted. And the points add up: the same rule can go on in 2028.

## 7. What was checked before the freeze

On 22 December 2026:

- **Stored answers, all 250 statements** (`reproduce --stored`): the prediction path gives the
  stored stances and tones, and predictions within 2 × 10⁻¹⁶ bp of the study's coefficients.
- **Dictionary and FinBERT rescored, 12 statements** spread from 1994 to 2026
  (`reproduce --stored --baselines --sample 12`): 12 of 12, scores within 9 × 10⁻⁷ of the stored
  ones, predictions within 2 × 10⁻⁸ bp.
- **Phi-4 itself, 4 statements**: a rehearsal of the whole command on the statement of 9 December
  2026 loaded the weights above, partly on one card and partly on the processor, and gave the
  stored stances on the four canaries. The new statement got a tone of 1.0. The rehearsal's file is
  not in the repository and counts for nothing. Phi-4 was not run again on the 246 others.
- **Refusals**, in the tests: a changed prompt, schema, seed or canary file, a canary read
  differently, a missing tag.

After the rehearsal, three type annotations were added to `forward_test.py`. Its sha256 is the only
line of the manifest that differs from the one the rehearsal ran with; the stored answers
were checked again after it.

**The weights are not on the server any more.** They were removed from `/opt/llm/models` around 12
December 2026, downloaded again for the rehearsal, checked, and deleted for lack of disk space
(15.6 GB). Before 27 January 2027:

```bash
curl -L -o /opt/llm/models/phi-4-Q8_0.gguf \
  https://huggingface.co/microsoft/phi-4-gguf/resolve/6edc2ef6664b739a8e11e62f2672ff6afe0c15ac/phi-4-Q8_0.gguf
sha256sum /opt/llm/models/phi-4-Q8_0.gguf   # f68df5d3a22a01ea9ec547741f42ee7fedbf949bf42ef526fb1944fa0cfaa110
```

Then serve them (`just llm-use research`, port 8000) and run `forward_test check`. Keeping a copy
outside this server is worth it: if the file disappears from its source, the test ends. FinBERT and
the dictionary are fetched again by the command, at their pinned versions, when they are not in
`data/`.

## 8. Amendments

Anything changed after the tag is listed here with its date and reason, before the next outcome is
known, under a new tag. The predictions already made are kept.

*None.*

## 9. Calendar

From the Federal Reserve's [FOMC calendar](https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm),
page last updated on 9 December 2026, read on 22 December 2026. The Fed notes that "each meeting
date is tentative until confirmed at the meeting immediately preceding it". The statement comes out
on the second day, at 2:00 p.m. Eastern time at every scheduled meeting of 2026.

| # | Meeting | Statement | Projections |
|---|---|---|---|
| 1 | 26–27 January | Wednesday 27 January 2027 | |
| 2 | 16–17 March | Wednesday 17 March 2027 | yes |
| 3 | 27–28 April | Wednesday 28 April 2027 | |
| 4 | 8–9 June | Wednesday 9 June 2027 | yes |
| 5 | 27–28 July | Wednesday 28 July 2027 | |
| 6 | 14–15 September | Wednesday 15 September 2027 | yes |
| 7 | 26–27 October | Wednesday 27 October 2027 | |
| 8 | 16–17 November | Wednesday 17 November 2027 | yes |

There is no meeting in December 2027; the next one is on 25–26 January 2028.
