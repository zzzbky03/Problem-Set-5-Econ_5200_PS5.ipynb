# Econ 5200 PS5: The Model They Want to Act On

## What this is
The growth team wanted to use a churn model to decide who gets a retention discount. I built the model, checked how good it is, and showed why ranking by churn risk is the wrong way to pick who gets the discount.

## What I did
- Simulated 10000 customers in three segments. The riskiest segment (new) does not respond to the discount, and only the price-sensitive segment does. The discount was given at random to half of the customers.
- Built a scikit-learn pipeline (imputing, scaling, encoding and the model) that is fitted inside the CV folds. I measured the leak from preprocessing before the split, and compared it with a leak I know is large.
- Compared a penalised logistic regression and a random forest with nested CV on average precision, and picked logistic.
- Checked the model on held-out data: metrics, calibration, top-decile lift, and the expected revenue at different targeting depths.
- Used the simulated truth to show what happens if the discount goes to the riskiest customers, and sized a randomised trial that would measure the real effect.
- Used AI to build T-learner and S-learner uplift models, and scored them against the true effect.

## Key findings
- The model ranks churn well: the top 10% churn at 3.05 times the average rate, and the probabilities are well calibrated.
- 98% of the top 10% by risk are new customers, who the discount does not help. Targeting them loses 8510 dollars instead of gaining the 12930 the plan expected.
- The discount only works on price-sensitive customers, cutting their churn by about 8 points.
- A trial within segments would need 2340 customers and cost 35100 dollars.
- The T-learner recovered the true effect well (correlation 0.93), because the effect here is large and tied to one segment.

## Files
- `Econ_5200_PS5.ipynb`: the notebook
- `src/churn_pipeline.py`: the module with build_pipeline, evaluate, targeting_value and the leak check
- `ai-appendix.md`: the full AI transcript for Phase 4

## How to run
Open the notebook in Colab and run Runtime > Restart and run all. It takes about 3 minutes.
