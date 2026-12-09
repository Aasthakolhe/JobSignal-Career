# JobSignal

A job posting trust analyzer. Paste a job description and get a Trust Score built from a trained fraud classifier and a salary realism check, with the specific phrases that raised suspicion. Includes user accounts and a personal check history.

## Results

| Metric | Value |
|---|---|
| Dataset | EMSCAD, 17,880 real job postings |
| Fraud rate in data | 4.84% (866 fraudulent postings) |
| Model | TF-IDF features + Logistic Regression (class-weight balanced) |
| Fraud recall | about 90% |
| ROC-AUC | about 0.98 |
| Average Trust Score, actual fraudulent postings | 29.7 / 100 |
| Average Trust Score, actual genuine postings | 79.3 / 100 |

## How the Trust Score works

1. **Text signal (65% weight).** The job title and description are converted to TF-IDF features and passed to a Logistic Regression classifier that outputs a fraud probability. The text score is (1 - probability) x 100.
2. **Salary realism (35% weight).** The posted salary midpoint is compared with the median for its industry using a z-score. Salaries far above the industry norm score low.
3. **Verdict.** 75 and above is Likely Genuine, 45 to 74 is Worth a Closer Look, below 45 is High Risk.
4. **Explainability.** The words in the posting with the largest positive model coefficients are shown as red-flag phrases.

## Project structure

```
JobSignal/
  src/01_load_explore_data.py      load and clean the dataset
  02_train_model.py                train and save the classifier
  03_salary_and_ghost_logic.py     salary realism score, ghost job logic
  04_daily_scraper.py              optional daily scraper (RemoteOK API)
  05_composite_trust_score.py      combine scores, charts, summary
  06_app.py                        simple single-page app
  07_app_main.py                   multi-page app with login
  auth/database.py                 SQLite users and check history
  pages/                           Trust Score Checker, My History
  models/                          trained model and vectorizer
  data/clean_job_postings.csv      cleaned dataset used for benchmarks
```

## Run locally

```
pip install -r requirements.txt
python -m streamlit run 07_app_main.py
```

To retrain from scratch, download the EMSCAD dataset as `data/fake_job_postings.csv`, then run the numbered scripts in order.

## Limitations

- The classifier is trained on English-language postings from one dataset, so it may not generalize to every job board or region.
- Salary benchmarks come from the postings that list a salary (about 2,500 of 17,880), and currencies are not normalized.
- Ghost job detection is implemented but needs several weeks of daily scraped data before it can be validated on real listings.
- The Trust Score is a screening aid, not proof that a posting is fraudulent.

## Tech stack

Python, pandas, scikit-learn, Streamlit, Plotly, SQLite, bcrypt
