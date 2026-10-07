# Generated tables

Regenerated from recorded artifacts by `qml_colon.analysis.figures`.
Do not edit by hand.

## Headline results

| arm | split | n | groups | accuracy | 95% CI | balanced acc | F1 | AUC |
|---|---|---|---|---|---|---|---|---|
| logistic_regression | test | 1474 | 77 | 0.9640 | [0.9361, 0.9866] | 0.9636 | 0.9655 | 0.9957 |
| svm_rbf | test | 1474 | 77 | 0.9790 | [0.9575, 0.9946] | 0.9785 | 0.9798 | 0.9956 |
| mlp | test | 1474 | 77 | 0.9654 | [0.9399, 0.9866] | 0.9648 | 0.9670 | 0.9947 |
| quantum (ideal) | test subset | 100 | 56 | 0.9800 | [0.9485, 1.0000] | 0.9800 | 0.9804 | 0.9868 |
| quantum (unmitigated) | test subset | 100 | 56 | 0.9800 | [0.9485, 1.0000] | 0.9800 | 0.9804 | 0.9856 |
| quantum (mitigated) | test subset | 100 | 56 | 0.9700 | [0.9333, 1.0000] | 0.9700 | 0.9703 | 0.9840 |

Classical arms cover the full 1,474-image test split; quantum arms cover the frozen 100-sample hardware subset drawn from it. All intervals bootstrap over prototype groups (design D7).

## Arm comparisons

| comparison | difference | 95% CI | p | verdict |
|---|---|---|---|---|
| unmitigated vs ideal | +0.0000 | [0.0000, 0.0000] | 1.0000 | **inconclusive** |
| mitigated vs ideal | -0.0100 | [-0.0326, 0.0000] | 0.7275 | **inconclusive** |
| mitigated vs unmitigated | -0.0100 | [-0.0326, 0.0000] | 0.7275 | **inconclusive** |

## Cloud execution cost audit

| arm | resilience | estimated (s) | actual (s) | ratio |
|---|---|---|---|---|
| unmitigated | 0 | 5.30 | 111.00 | 20.94x |
| mitigated | 2 | 29.80 | 357.00 | 11.98x |
| **total** | | **35.10** | **468.00** | **13.33x** |

One campaign consumed 78% of the 600-second monthly ceiling against a predicted 6%, leaving 132 seconds.
