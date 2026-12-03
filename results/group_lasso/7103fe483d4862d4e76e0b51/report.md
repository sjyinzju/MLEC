# group_lasso: test

run_id: `7103fe483d4862d4e76e0b51`; purpose: `RESEARCH`; suite: `core`.

Development results were used for selection and warning workpoints; test results are time-forward evaluations of the locked plan.

## Prediction performance

See [classification](tables/core_classification.md) and [seven-target regression](tables/core_regression.md). The `mean` seed rows average losses/metrics, not probabilities. `n` counts dated windows once.

Naive historical frequency, current memberships/state persistence and past-20-day continuous persistence are included. Core models retain all seven targets and report original-unit errors.

## Macro increment

- 000905.SH classification: 0.113321, 95% interval [-0.143525, 0.382995]; LOWER_LOSS_WITH_MACRO.
- 000300.SH regression: -0.0237864, 95% interval [-0.0408711, -0.00328592]; HIGHER_LOSS_WITH_MACRO.
- 000985.SH classification: -0.131237, 95% interval [-0.218356, -0.052462]; HIGHER_LOSS_WITH_MACRO.
- 000852.SH regression: -0.0183331, 95% interval [-0.040839, 0.0078948]; HIGHER_LOSS_WITH_MACRO.
- 000852.SH classification: -0.0398705, 95% interval [-0.101168, 0.0113893]; HIGHER_LOSS_WITH_MACRO.
- 000300.SH classification: 0.027953, 95% interval [-0.137742, 0.265039]; LOWER_LOSS_WITH_MACRO.
- 000905.SH regression: -0.0172368, 95% interval [-0.0393747, 0.00840587]; HIGHER_LOSS_WITH_MACRO.
- 000985.SH regression: -3.25606e-06, 95% interval [-5.80174e-06, -1.03623e-06]; SMALL_RELATIVE_EFFECT_BELOW_0.1_PERCENT.

Intervals use synchronous calendar blocks, including empty weeks. Centered-null one-sided p values use finite-repetition correction. Annual results and 4/12-week sensitivities accompany the 8-week primary block. Accuracy/F1 gain is right-minus-left. Intervals refer to the named loss.

Elastic Net is the linear reference. Cross-model Holm correction is pending the complete preregistered nonlinear family set; no adjusted value is fabricated.

## Warning value

See [warning workpoints](tables/warning_value.md). Burden targets 5/10/20/30% were specified before execution; thresholds come only from development. Detection–false alarm, precision–recall and drawdown coverage–burden curves are saved. Alarm segments and repeat windows are separate from window metrics. Undefined event contrasts are reported explicitly; no unique economic optimum or crisis lead time is claimed.

## Coverage and limits

Selected logical monthly tasks: 1316; unique physical fits: 1316. Unscored prediction rows across analysis references: 112; these are immature windows, not normal-state labels or failed predictions.

Runtime quality includes failed candidates, actual estimator/calibrator calls, convergence retries and economic boundary violations. Penalized coefficients describe prediction associations, not causal effects.

Completed core suite only: M/M+Z. All 96 fixed_full_params configurations were NOT EXECUTED. Publication-lag, market-module, data-view and alternative-dictionary extensions remain outside this run. Registered unimplemented model families are .

The test era was viewed in the first Elastic Net run. Numerical equivalence uses 128 machine eps times max(1, baseline loss). Effects below 0.1% relative loss are labeled small, with the original scores and intervals retained.

Data version: `5d57508f09249cf50b1a2e52`. Interface: `21f182db204eb235283a552d052c51999288f15271e407cadf69a4958299879a`. Experiment code: `65f8121376bdd663f518399a4695f269dc7ac761510c73b7bea0891f444d9ae6`.
