@'
# Customer Churn Prediction & Campaign Analytics

An end-to-end machine learning platform for customer intelligence, churn prediction, and retention decision support.

[**Full Technical Documentation — GitHub Wiki**](https://github.com/Ayush-Sarkar-04/Customer-Churn-Prediction/wiki)

## Features

- 90-day churn prediction using four selectable ML models
- RFM customer segmentation and retention prioritization
- Revenue exposure estimation
- Risk-based and economic-value-based targeting
- Retention budget simulation
- Campaign analytics and recommendations
- Interactive Streamlit dashboard and custom CSV uploads

## Tech Stack

Python | Pandas | NumPy | scikit-learn | Streamlit | Plotly | pytest

## Getting Started

```bash
python -m pip install -r requirements.txt
python -m streamlit run app/app.py
```

## Testing

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

448 automated tests passed.

## Documentation

Visit the [GitHub Wiki](https://github.com/Ayush-Sarkar-04/Customer-Churn-Prediction/wiki) for system architecture, model evaluation, analytical methodology, backend APIs, and limitations.
'@ | Set-Content README.md -Encoding UTF8
