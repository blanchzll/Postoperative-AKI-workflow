# Perioperative AKI risk assessment in gastrointestinal cancer surgery

Analysis code for the BJA manuscript. The unit of analysis is an operation. The primary analysis applies a common ridge logistic regression and compares lists at fixed capacity within each hospital. The geographic and temporal development series evaluate model selection separately. The software also includes the postoperative day 1 creatinine update, published clinical score comparisons, SHAP calculations, INSPIRE analyses, and trial planning.

## Run the numerical replay

Use Python 3.12 and the frozen package versions in `requirements.txt`. In the study environment, the numerical replay, including the sample-size and Monte Carlo calculations, reproduced all 19 supplementary tables and passed 38 groups of manuscript checks. The BJA baseline table and publication workbooks were checked against their reference cells.

```sh
python -m pip install -r requirements.txt
python run_analysis.py --help
python run_analysis.py --inputs /path/to/AKI_reviewer_code --out ./aki-results
```

The input directory is the extracted reviewer resource supplied with the study. The runner reads its `aggregate/`, `expected/`, `plots/data/` (numerical source values), and `replay/` input folders. Choose a new or empty output directory. To check the BJA Table 1 cells and rebuild the formatted publication workbooks in the same run, also pass `--bja /path/to/06_Figure_Table_Reproduction`. Outputs include baseline characteristics, tables T01–T19, candidate-model summaries, sensitivity estimates, trial calculations and the claim-level verification record.

**中文入口**　先解压审稿复现资源，将 `--inputs` 指向其中的 `AKI_reviewer_code`。常规运行从冻结的汇总资料生成数值表，并核对论文的关键数字。医院原始数据和逐台预测需按相应机构的授权条件取得。下面的七个入口用于从授权资料重拟合、重建名单或核对个别分析。

## Source map

| Location | Analyses |
| --- | --- |
| `steps/01–03` | Preoperative ranking, changes in list membership at surgery end, and the union compared with preoperative selection at the same final capacity in every hospital |
| `steps/04–09` | POD1 update, assumed collection costs, published scores, 600 supplementary records, INSPIRE and model explanations |
| `steps/10–13` | Trial scenarios and power simulation, development folds, sensitivity and calibration |
| `steps/15–16` | Table-by-table verification and checks against reported results |
| `tables/` | Numerical inputs, baseline characteristics, table assembly, publication workbooks and cell checks |
| `controlled/`, `replay/程序/`, `replay/原分析代码/` | Restricted-data entry points and source implementations |
| `original/` | Model development, imputation, tuning, calibration, feature selection, fixed evaluation and related historical analyses, organised by originating run |

Step numbers match the reviewer package. Step 14 generated figures and is omitted from this code release.

## Restricted-data analyses

For example, request the arguments for the domestic refit:

```sh
python run_analysis.py --inputs /path/to/AKI_reviewer_code --out ./refit-help --controlled 01 -- --help
```

The controlled entry points are (01) domestic model refit, (02) domestic list reconstruction, (03) paired patient bootstrap within hospitals, (04) local INSPIRE refit, (05) POD1 metrics from saved predictions, (06) supplementary-record evaluation and (07) published-score comparison. Supply the approved inputs and a fresh destination wherever the command requests them.

Historical scripts document their originating runs and may depend on additional libraries, project-specific file layouts and locked intermediate files. Use a separate writable analysis workspace to run them. Study-specific installation paths have been generalised, and individual record notes have been omitted. Access to Chinese hospital records is arranged through their custodians. INSPIRE access is governed by its data-use agreement. The repository distributes source code, without patient records, prediction files, model weights or figure-rendering code.
