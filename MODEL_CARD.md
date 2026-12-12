# Model Card: Campus Fingerprints early-warning model (v1)

**Owner:** Әмір Саят (RK2, ML II) · **Date:** 2026-12-12 · **Data:** OULAD (public, anonymised), 29,496 enrolments

## Intended use
Group-level monitoring only: what share of a *cohort / module* shows early disengagement, so that **support resources** (tutor hours, course design fixes) can be planned. The API refuses groups smaller than 10 students and never returns individual scores.

## Out of scope (must not be used for)
Labelling, ranking or contacting individual students; admissions; grading; any punitive decision; any use where the label is visible to the student or to staff who grade them.

## Model
HistGradientBoosting on 14 behaviour features from the first 60 days (VLE clicks, activity mix, early assessments, previous attempts, credits). No sensitive attributes as inputs. Threshold 0.5.

## Performance (5 random splits, mean ± std)
- ROC AUC: 0.847 ± 0.005
- Accuracy: 0.771 ± 0.005

## Fairness (test split, group minus rest, 95% bootstrap CI)
- Deprived areas (IMD 0–30%): DP +0.087 [95% CI +0.066, +0.109]; FPR +0.023 [95% CI -0.000, +0.047]
- Disabled: DP +0.118 [95% CI +0.084, +0.155]; FPR +0.063 [95% CI +0.023, +0.104]
- Age 35+: DP -0.087 [95% CI -0.109, -0.065]
- Proxy check (folds roughly follow modules): behaviour alone predicts deprivation with AUC 0.51 (0.5 = no information), behaviour + region with AUC 0.63; strongest single proxy: `mean_score` (AUC 0.57).
- Mitigation tested: group thresholds that equalise FPR (accuracy 0.771 vs 0.772); reweighing.

## Known risks
1. **Self-fulfilling label:** simulation shows that if a label discourages students (δ = +0.3) it creates about 1.2 pp extra failures while *appearing* more accurate.
2. Historical outcomes encode structural disadvantage; the model reproduces it through proxies.
3. Distribution shift (new LMS, new cohort, economic shock): monitored with PSI / KS, see README.
4. Synthetic-data release: DCR check only, **no formal differential privacy**; the VAE produced on average 1.8 exact copies of training records (likely identical zero-activity profiles), the WGAN-GP none.

## Would I sign this card?
Yes, **for group-level planning only**, and only with a randomised pilot that measures the effect of any intervention (δ) before scale-up. No, for any individual-level use.
