# Case Study 94: Wholesale Dealer Segments by Annual Spend

**Machine Learning Fundamentals | Module VII - Unsupervised Learning**

## Objective

A food distributor wanted to group wholesale dealers by yearly spend so each group could get a suitable offer. This study built a K-Means model and deployed a Streamlit Segment Finder app.

## Method

We used a synthetic dataset of 440 dealers with annual spend in five categories: grains, dairy, frozen items, packaged goods, and spices. The features were scaled with StandardScaler. K-Means was trained for k = 1 to 10. We chose k = 4 because the elbow in WCSS falls sharply from 387.05 at k = 3 to 41.77 at k = 4, and the silhouette score was highest at 0.8671 for k = 4. The scaler and model were saved for the app.

## Segments and Offers

Each segment was named from its average spend, using its highest category and its total spend.

| **Segment** | **Suggested Offer** |
|---|---|
| Bulk Grain Buyers | 6% Volume Rebate on Sack & Bulk Grain Orders (min. 50 bags) |
| Dairy and Frozen Specialists | Free Cold-Chain Express Delivery + 5% Combo Discount on Dairy & Frozen |
| Packaged Goods Retailers | Buy-10-Get-1-Free Case Scheme on Packaged Foods & Spices |
| Small Budget Dealers | Low Minimum-Order Starter Bundle + 15-Day Interest-Free Credit |

## Conclusion

The model found four clear dealer segments, and each got a matching offer. The Streamlit Segment Finder app lets the distributor enter a new dealer's five spends and instantly see the assigned segment and its profile.
