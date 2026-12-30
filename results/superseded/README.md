# Superseded results

Kept for transparency. **Do not cite these numbers as results of the project.**

## v1 (2026-12-30)

Freeze 1 of the confirmatory evaluation, its tuning logs, its settings and its post-hoc analysis. Runs: commit `ab4c6ba`.

**Why invalid.** Flow tracked between two count images describes the motion between the centres of two consecutive windows. The code assigned it to the centre of the later window, 25 ms too late. Count images were the selected
front end, so every fusion result was affected. All models shared the same inputs, but settings had been tuned with the error.

**What was done.** The time stamp was corrected and a regression test added. The tuning procedure, the evaluation plan, the hypotheses, the decision rule and the analysis code were left unchanged and executed again (freeze 2,
protocol amendment 2.0). Settings changed only through that repeated procedure.

**Main outcome of v1**, for comparison: H1 not supported (M4 against M3: -75 % and -11 %, both intervals including zero); M4 worse than M3 on all 12 synthetic recordings.
