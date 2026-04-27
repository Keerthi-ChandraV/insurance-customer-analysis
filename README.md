# Insurance Customer Persona Analysis

Unsupervised machine learning project to discover natural customer 
personas in insurance data — without using any predefined rules or labels.

## Key Finding

K-Means clustering identified 4 distinct customer personas from 1,338 records:

| Cluster | Personas | Customers | Avg Charges | Smoker Rate |
|---|---|---|---|---|
| 0 | Older Moderate Risk | 408 | $12,593 | 10% |
| 1 | High Risk Smokers | 165 | $40,308 | 90% |
| 2 | Young Families | 346 | $10,709 | 12% |
| 3 | Young Healthy | 419 | $5,397 | 10% |

Cluster 1 represents only 12% of customers but generates 
charges 7.5x higher than the lowest risk group — 
discovered purely from age, BMI, children and charges 
without smoking status as an input.

## Tools Used
- Python 3.12
- pandas
- scikit-learn (KMeans, StandardScaler)
- matplotlib

## Files
- `insurance_persona_analysis.py` — full analysis script
- `elbow_curve.png` — optimal K selection chart
- `customer_personas.png` — persona visualisation
- `insurance_with_personas.csv` — dataset with cluster labels

## How to Run
```bash
pip install pandas scikit-learn matplotlib
python insurance_persona_analysis.py
```

## Business Insight
High risk smokers (Cluster 1) are significantly underpriced 
relative to their actual cost burden. Premiums for this segment 
should be recalibrated to reflect true risk exposure.

## Dataset
Medical Insurance Charges dataset from Kaggle.
