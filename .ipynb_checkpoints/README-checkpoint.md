# Student Dropout & Academic Success (12k) 2026

> **Synthetic dataset.** Every row was generated with Python to mimic a university cohort across 8 programs. It contains no real students and no personal data. Patterns reflect how the generator was built, not the real world. This is a statistical simulation, not a medical, psychological or HR study. Do not use it to draw conclusions about real people.

## What is this?

A university student dataset with a clear prediction target. **12,000 rows, 23 columns, one CSV (~1171 kB).** `dropout` = 1 if the student left before graduating (about 22%).

## Why should you use it?

- **Clean, complete data**: no missing values, no joins needed
- **Two targets**: `dropout` (classification) and `final_gpa` (regression)
- **Leakage practice**: outcome columns are clearly separated so you can practice avoiding target leakage
- **Fast to start, still interesting**: nonlinear effects, interactions and noise, so tuned models beat simple baselines
- **Universal appeal**: a relatable topic that is easy to explain and visualize

## Columns

| Column | Type | Description |
|--------|------|-------------|
| `student_id` | int | Unique identifier |
| `age_at_enrollment` | int | Age when enrolled |
| `gender` | int | Female, Male or Non-binary |
| `international` | int | 1 if an international student |
| `first_generation` | int | 1 if first in family to attend university |
| `scholarship` | int | 1 if on a scholarship |
| `program` | int | Degree program (8 groups) |
| `high_school_gpa` | float | High-school GPA (1.5-4.0) |
| `admission_score` | int | Admission test score (30-100) |
| `attendance_pct` | float | Class attendance % |
| `study_hours_week` | float | Self-reported study hours per week |
| `part_time_job_hours` | int | Paid work hours per week |
| `lms_logins_week` | float | Learning-platform logins per week |
| `ai_tool_hours_week` | float | Hours per week using AI study tools |
| `stress_index` | float | Stress index (1-10) |
| `commute_km` | float | Commute distance in km |
| `financial_aid_usd_k` | float | Financial aid in USD thousands |
| `tuition_debt` | int | 1 if behind on tuition payments |
| `sem1_gpa` | float | First-semester GPA |
| `sem1_credits_passed_pct` | float | % of first-semester credits passed |
| `sem2_gpa` | float | Second-semester GPA |
| `final_gpa` | float | Final GPA (regression target, outcome) |
| `dropout` | int | **Classification target**: 1 if dropped out |

**Outcome columns (do not use as features when predicting `dropout`):** `final_gpa`, `dropout`

## Suggested Tasks

- **Classification:** predict `dropout` from first-year features (drop `final_gpa`)
- **Regression:** predict `final_gpa`
- **Early warning:** how early (after semester 1 only) can at-risk students be flagged?
- **Fairness:** compare model errors across `first_generation`, `international` and `gender`
- **Analysis:** is a part-time job or low attendance the stronger dropout signal?

## Quick Start

```python
import pandas as pd

df = pd.read_csv("student_dropout.csv")
print(df.shape)
print(f"Positive rate of dropout: {df['dropout'].mean():.1%}")

outcomes = ['final_gpa', 'dropout']
X = df.drop(columns=['student_id'] + outcomes)   # 20 launch-time features
y = df["dropout"]
```

## How the data was generated

A hidden "quality" variable plus marketing/context variables drive the features, and the outcomes follow from them through logistic and log-normal relationships with random noise. Random seed: 2501. Treat conclusions as properties of the generator, which makes this a good sandbox for practicing modelling, EDA and evaluation.

## License

CC0 Public Domain
