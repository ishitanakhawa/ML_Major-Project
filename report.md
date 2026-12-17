# Case Study No. 94: Wholesale Dealer Segments by Annual Spend
**Course:** Machine Learning Fundamentals (Module VII – Unsupervised Learning | CO4)

## 1. Objective
A food distributor wants to group its wholesale dealers by yearly spending across five product categories — Grains, Dairy, Frozen items, Packaged goods, and Spices — so that each group can get a suitable offer. This study builds a K-Means model, chooses the number of segments with proper justification, and deploys a Streamlit Segment Finder app that assigns a new dealer to a segment and shows what that segment looks like.

## 2. Problem Statement
By finding natural spending groups with K-Means clustering and deploying a Streamlit app, the distributor can assign any new dealer to a segment and give them a targeted offer.

## 3. Dataset Used
A synthetic dataset (`dealers.csv`) of **440 wholesale dealers** was generated using Python's `random` module (`seed=42`) with six columns: `Dealer_ID` and five positive annual spend columns (`Grains`, `Dairy`, `Frozen`, `Packaged`, `Spices`, all in INR). Four natural spending patterns were simulated and the rows shuffled, with zero missing values and zero duplicates.

## 4. Why Feature Scaling Was Needed
`Dealer_ID` was excluded and `StandardScaler` was applied to the five spend columns before clustering. Because K-Means relies on Euclidean distance, categories with larger rupee values or wider variance would dominate distance calculations without scaling; standardizing gives every category a mean of 0 and standard deviation of 1. The fitted scaler is saved (`scaler.pkl`) so new dealers are transformed identically at prediction time.

## 5. Choosing the Number of Segments (k)
K-Means was evaluated for **k = 1 to 10** on the scaled data using two methods:

- **Elbow Method (WCSS / Inertia):** WCSS fell sharply from `2200.00` (k=1) → `1221.28` (k=2) → `387.05` (k=3) → **`41.77` (k=4)**, after which the curve flattened (`35.25` at k=5, down to `23.25` at k=10). The clear elbow is at **k = 4** — beyond it, extra clusters barely reduce error.
- **Silhouette Score:** **k=4 gave the highest score of all — `0.8671`** (k=3: `0.7331`, k=5: `0.7362`, falling to ~`0.42` by k=10), meaning the four clusters are very well separated.

Both methods agree on **k = 4** as the final number of segments.

## 6. Dealer Segments and Suggested Offers

| Cluster | Segment Name | Dealers | Key Spending Behaviour (Avg Annual INR) | Suggested Offer |
| :--- | :--- | :---: | :--- | :--- |
| 0 | **Dairy and Frozen Specialists** | 105 | Highest Dairy (`3,60,254`) & Frozen (`3,20,504`) | Free Cold-Chain Express Delivery + 5% Combo Discount on Dairy & Frozen |
| 1 | **Bulk Grain Buyers** | 115 | Highest Grains (`4,48,039`), low elsewhere | 6% Volume Rebate on Sack & Bulk Grain Orders (min. 50 bags) |
| 2 | **Packaged Goods Retailers** | 110 | Highest Packaged (`4,25,528`) & Spices (`2,21,221`) | Buy-10-Get-1-Free Case Scheme on Packaged Foods & Spices |
| 3 | **Small Budget Dealers** | 110 | Low spend across all categories (`~41k–71k`) | Low Minimum-Order Starter Bundle + 15-Day Interest-Free Credit |

## 7. Conclusion
K-Means clustering (k=4, final WCSS `41.77`, Silhouette Score `0.8671`) separated the 440 dealers into four distinct, actionable business segments based on category spending, and each segment got a matching offer. The saved scaler, model, cluster names and profile table are loaded by the Streamlit app (`app.py`), which lets the distributor classify new dealers instantly and match each one with a relevant offer.
