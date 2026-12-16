# APL Logistics — Supply Chain & Machine Learning Analytics

An end-to-end, production-ready Machine Learning and Supply Chain Analytics platform built on **180,519** global order records (`data/APL_Logistics.csv`). The project combines automated financial auditing, K-Means customer value segmentation, Random Forest order profitability prediction, and an interactive multi-tab Streamlit dashboard.

---

## Key Findings
- **Portfolio Financials**: **$36.78M** gross sales | **$3.97M** net profit (**10.78%** gross margin) | **$3.73M** discount erosion | **18.71%** loss-making orders (`Profit < 0`).
- **Discount Erosion**: Average order profit declines from **$26.67** at `0%` discount to **$17.68** at `20%` discount.
- **Customer Segmentation (K-Means, k=4)**: Segments **20,652** customers into 4 Value Tiers (Silhouette Score: **0.3819**), contrasting Platinum accounts (`$702.21` avg profit) with discount-heavy At-Risk accounts (`17%` avg discount, `$36.13` avg profit).
- **Profitability Classifier (Random Forest)**: Achieves **80.63%** accuracy and **0.8928** F1-score, with `Product Price` (`38.54%`) and `Order Item Discount Rate` (`35.15%`) as the top predictors.

---

## Project Architecture

```text
UM-P1/
├── data/
│   └── APL_Logistics.csv                  # Raw supply chain dataset (180,519 orders)
├── models/
│   ├── kmeans_model.pkl                   # Trained K-Means (k=4) clustering model
│   ├── scaler.pkl                         # StandardScaler for customer features
│   ├── rf_profit_model.pkl                # Random Forest profitability pipeline
│   └── customer_segments.csv              # Customer-level tier assignments
├── notebooks/
│   └── 01_EDA_and_ML_Modeling.ipynb       # Financial audit, EDA & ML modeling notebook
├── src/
│   └── train_pipeline.py                  # Automated ETL, ML training & artifact export
├── docs/
│   ├── Research_Paper.md                  # Full empirical research paper
│   └── Executive_Summary.md               # 1-page leadership & stakeholder brief
├── app.py                                 # Multi-tab interactive Streamlit dashboard
├── requirements.txt                       # Python dependencies
└── README.md
```

---

## Dashboard Preview

| View | Description |
| :--- | :--- |
| **Revenue & Profit Overview** | Global market comparison, regional scatter matrix, shipping mode & delivery status impact *(Screenshot placeholder)* |
| **Customer Value & ML Segmentation** | K-Means 4-tier breakdown, Sales vs. Profit cluster scatter, Top/Bottom 10 customers *(Screenshot placeholder)* |
| **Product & Category Performance** | Top 15 profitable categories, margin traps, and searchable product margin table *(Screenshot placeholder)* |
| **Discount Impact & What-If Simulator** | Discount erosion curve, margin boxplots, and live ML + financial What-If simulator *(Screenshot placeholder)* |

---

## Local Setup & Run Instructions

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the ML Training Pipeline** (generates `models/*.pkl` and `models/customer_segments.csv`):
   ```bash
   python src/train_pipeline.py
   ```

3. **Launch the Streamlit Dashboard**:
   ```bash
   streamlit run app.py
   ```

4. **Explore the Jupyter Notebook** (optional):
   ```bash
   jupyter notebook notebooks/01_EDA_and_ML_Modeling.ipynb
   ```
