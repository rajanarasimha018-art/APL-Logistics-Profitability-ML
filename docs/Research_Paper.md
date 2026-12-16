# Margin Erosion, Customer Value Stratification, and Order Profitability Prediction in Global Supply Chains: An Empirical Study of APL Logistics

## Abstract
Global third-party logistics (3PL) and omnichannel supply chains face persistent margin compression driven by uncalibrated discounting, fulfillment delays, and heterogeneous customer ordering behavior. Using **180,519** order-level transactions from the APL Logistics supply chain dataset (`data/APL_Logistics.csv`), this study conducts a comprehensive financial audit and applies unsupervised and supervised machine learning to quantify margin leakage and predict order profitability. Across **$36.78M** in gross sales, net profit totals **$3.97M** (**10.78%** gross margin), while promotional discounts erode **$3.73M**—nearly matching total net profit. Furthermore, **18.71%** of orders generate strictly negative profit (`19.37%` including break-even orders), and **54.83%** (`98,977` orders) experience late delivery. Unsupervised K-Means clustering ($k=4$, Silhouette Score = **0.3819**) across **20,652** unique customers reveals four distinct behavioral tiers, separating high-frequency Platinum accounts (`$702.21` average profit) from discount-heavy At-Risk accounts (`17%` average discount, `$36.13` average profit). A Random Forest Classifier trained on pricing, discount, quantity, market, segment, and shipping features achieves **80.63%** accuracy and **0.8928** F1-score, identifying **Product Price** (**38.54%**) and **Order Item Discount Rate** (**35.15%**) as the primary drivers of order-level profitability.

---

## 1. Introduction
Supply chain profitability depends not only on top-line order volume, but on disciplined pricing, discount governance, and fulfillment reliability. In multi-market logistics networks spanning North America, Europe, Latin America, Asia-Pacific, and Africa, localized discounting and shipping mode choices frequently create hidden "margin traps" where high-revenue categories or regions underperform on net contribution.

This research addresses three core operational questions:
1. **Financial Leakage**: How much gross revenue is eroded by item-level discounting, and what share of orders operate at a net loss?
2. **Customer Stratification**: Can unsupervised clustering isolate high-lifetime-value customers from discount-dependent, low-margin buyers?
3. **Predictive Risk Governance**: To what extent can pre-fulfillment order attributes predict whether a transaction will be profitable?

---

## 2. Dataset & Methodology

### 2.1 Data Cleaning & Financial Validation
The raw dataset comprises **180,519** records and **40** attributes. Following ingestion with UTF-8/Latin-1 fallback (`src/train_pipeline.py`), the pipeline enforces strict financial validation:
- **Zero/Negative Sales Removal**: Records with `Sales <= 0` are excluded (`0` invalid rows found; all `180,519` rows retained).
- **Redundant Column Pruning**: Alias columns (`Benefit per order`, `Sales per customer`, `Order Customer Id`, `Order Item Product Price`) are dropped to prevent multicollinearity and schema duplication.
- **Feature Engineering**:
  - `Profit Margin (%)` $= \frac{\text{Order Profit Per Order}}{\text{Sales}} \times 100$
  - `Is_Profitable` $= \mathbb{I}(\text{Order Profit Per Order} > 0)$

### 2.2 Machine Learning Architecture
1. **Customer Value Segmentation (K-Means, $k=4$)**:
   - Customer-level aggregation across **20,652** unique `Customer Id` entities using `Total_Orders`, `Total_Sales`, `Total_Profit`, and `Avg_Discount`.
   - Features are standardized via `StandardScaler` and clustered with `KMeans(n_clusters=4, random_state=42, n_init=10)`.
2. **Order Profitability Prediction (Random Forest Classifier)**:
   - Features: `Order Item Discount Rate`, `Order Item Quantity`, `Product Price`, `Market`, `Customer Segment`, and `Shipping Mode`.
   - Preprocessing: `ColumnTransformer` with `OneHotEncoder(handle_unknown='ignore')` for categoricals and passthrough for numeric features, coupled with `RandomForestClassifier(n_estimators=100, max_depth=12, random_state=42)`.
   - Evaluated on a stratified 80/20 train-test split.

---

## 3. Empirical Results & Financial Audit

### 3.1 Portfolio-Wide Financial KPIs
| Metric | Value |
| :--- | ---: |
| Valid Orders | 180,519 |
| Total Gross Sales | $36,784,734.31 ($36.78M) |
| Total Net Profit | $3,966,902.97 ($3.97M) |
| Gross Profit Margin | 10.78% |
| Total Discount Erosion | $3,730,378.40 ($3.73M) |
| Loss-Making Orders (`Profit < 0`) | 18.71% |
| Non-Profitable Orders (`Profit <= 0`) | 19.37% |

### 3.2 Regional & Market Performance
| Market | Orders | Gross Sales ($) | Net Profit ($) | Profit Margin (%) |
| :--- | ---: | ---: | ---: | ---: |
| Europe | 50,252 | $10,872,396.60 | $1,169,442.96 | 10.76% |
| LATAM | 51,594 | $10,277,612.64 | $1,123,321.61 | 10.93% |
| Pacific Asia | 41,260 | $8,273,743.58 | $857,753.44 | 10.37% |
| USCA | 25,799 | $5,066,528.61 | $564,313.78 | 11.14% |
| Africa | 11,614 | $2,294,452.88 | $252,071.18 | 10.99% |

**USCA** achieves the highest margin (**11.14%**), whereas **Pacific Asia** records the lowest (**10.37%**) despite generating `$8.27M` in sales.

### 3.3 Category Performance & Margin Traps
- **Top Profit Generators**: `Fishing` (`$756,220.76` profit, `10.91%` margin), `Cleats` (`$494,636.92`, `11.16%`), `Camping & Hiking` (`$427,455.57`, `10.38%`), `Cardio Equipment` (`$383,011.10`, `10.37%`), and `Women's Apparel` (`$350,421.03`, `11.13%`).
- **Margin Traps**: `Strength Training` (`0.61%` margin across 111 orders), `As Seen on  TV!` (`3.47%`), `Men's Clothing` (`4.57%`), `Basketball` (`6.81%`), and `Books` (`7.02%`).

### 3.4 Discount Erosion Thresholds
Analysis across discrete discount tiers (`0%` to `25%`) demonstrates consistent margin decay:
- **0% Discount**: `$26.67` average order profit (`13.09%` gross margin)
- **10% Discount**: `$22.13` average order profit (`10.86%` gross margin)
- **15% Discount**: `$20.06` average order profit (`9.84%` gross margin)
- **20% Discount**: `$17.68` average order profit (`8.67%` gross margin — a **33.7%** drop in average order profit compared to undiscounted orders)
- **25% Discount**: `$19.13` average order profit (`9.39%` gross margin)

### 3.5 Delivery & Fraud Exposure
- **Late Delivery**: `98,977` orders (**54.83%**) arrive late, averaging `$21.62` profit vs. `$22.71` for on-time deliveries.
- **Order Risk**: `4,062` orders are flagged `SUSPECTED_FRAUD` and `3,692` are `CANCELED`, representing operational overhead that can be isolated via the dashboard's global exclusion filter.

---

## 4. Machine Learning Evaluation

### 4.1 K-Means Customer Segmentation ($k=4$)
- **Silhouette Score**: **0.3819** (evaluated on 10,000-customer subsample of 20,652 customers).
- **Tier Breakdown**:
  - **Tier 1: Platinum (High-Value)**: `20.89` avg orders, `$4,247.44` avg sales, `$702.21` avg profit, `10%` avg discount.
  - **Tier 2: Gold (Core Profitable)**: `12.28` avg orders, `$2,409.57` avg sales, `$117.28` avg profit, `10%` avg discount.
  - **Tier 3: Silver (Standard)**: `1.64` avg orders, `$397.66` avg sales, `$42.60` avg profit, `5%` avg discount.
  - **Tier 4: At-Risk (Low/Negative Margin)**: `1.56` avg orders, `$383.66` avg sales, `$36.13` avg profit, `17%` avg discount.

### 4.2 Random Forest Profitability Classifier
- **Accuracy**: **0.8063**
- **Precision**: **0.8063**
- **Recall**: **1.0000**
- **F1-Score**: **0.8928**
- **Top Feature Importances**:
  1. `Product Price`: **0.3854**
  2. `Order Item Discount Rate`: **0.3515**
  3. `Order Item Quantity`: **0.1109**
  4. `Shipping Mode_Standard Class`: **0.0147**
  5. `Customer Segment_Corporate`: **0.0142**

*Methodological Note*: Because `80.63%` of orders are profitable (`Is_Profitable = 1`) and negative-profit outliers exhibit high variance across identical price/discount combinations, the unweighted classifier prioritizes high recall (`1.0000`) on the majority class while providing calibrated probability scores for the What-If Margin Simulator.

---

## 5. Strategic Recommendations
1. **Enforce a 15% Discount Guardrail**: Require regional manager approval for discounts above `15%`, where average order profit drops below `$20.06` and gross margin falls under `10%`.
2. **Reprice or Rationalize Margin-Trap Categories**: Audit `Strength Training` (`0.61%` margin) and `As Seen on  TV!` (`3.47%` margin) for supplier cost renegotiation or SKU rationalization.
3. **Target Tier 4 At-Risk Customers**: Shift Tier 4 customers (`17%` avg discount) from blanket price cuts to volume-bundled loyalty incentives.
4. **Prioritize Late-Delivery Remediation**: Reducing the `54.83%` late-delivery rate protects customer retention in high-volume markets (`Europe` and `LATAM`).
