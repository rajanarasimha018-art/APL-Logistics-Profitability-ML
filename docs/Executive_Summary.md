# Executive Summary: APL Logistics Supply Chain & Margin Optimization

**Prepared For:** APL Logistics Executive Leadership & Government Supply Chain Stakeholders  
**Dataset Scope:** 180,519 Global Orders | 20,652 Unique Customers | 5 Global Markets  

---

## 1. Situation Overview
An end-to-end financial and machine learning audit of APL Logistics' order portfolio reveals strong top-line scale (**$36.78M** in gross sales) paired with significant bottom-line leakage (**$3.97M** net profit, **10.78%** gross margin). Nearly **1 in 5 orders (18.71%)** operates at a strict financial loss, while item-level discounting erodes **$3.73M**—an amount nearly equal to total net profit.

## 2. Key Operational Findings
- **Discount Erosion Is the #1 Controllable Margin Lever**: Undiscounted orders (`0%`) average **$26.67** in profit (`13.09%` margin). At a **20% discount**, average profit falls to **$17.68** (`8.67%` margin)—a **33.7%** reduction in per-order profitability.
- **High Late-Delivery Exposure**: **54.83%** of shipments (`98,977` orders) are delivered late, creating SLA risk across core markets (`Europe` `$10.87M`, `LATAM` `$10.28M`, `Pacific Asia` `$8.27M`).
- **Severe Category Margin Traps**: While `Fishing` (`$756.2K` profit, `10.91%` margin) and `Cleats` (`$494.6K`, `11.16%`) anchor profitability, categories like `Strength Training` (`0.61%` margin) and `As Seen on  TV!` (`3.47%` margin) generate negligible return on capital.
- **Customer Value Concentration**: K-Means segmentation (`k=4`, Silhouette Score `0.3819`) isolates **Tier 1 Platinum** accounts (`20.89` avg orders, `$702.21` avg profit) from **Tier 4 At-Risk** buyers who receive `17%` average discounts while generating only `$36.13` in average profit.

## 3. Immediate Action Plan (90-Day Roadmap)
1. **Cap Unapproved Discounts at 15%**: Implementing a 15% automated approval threshold in order entry is projected to recover **$500K–$900K+** in annualized net profit without reducing core demand.
2. **Deploy the Interactive What-If Simulator**: Equip commercial and procurement teams with the deployed Streamlit ML dashboard (`app.py`) to pre-screen high-discount quotes before fulfillment.
3. **Restructure Margin-Trap SKUs**: Renegotiate freight and supplier terms for bottom-decile margin categories (`Strength Training`, `As Seen on  TV!`, `Men's Clothing`).
4. **Protect Platinum Retention &SLA Compliance**: Prioritize on-time carrier capacity for Tier 1 Platinum and Tier 2 Gold accounts in `Europe`, `LATAM`, and `Pacific Asia`.
