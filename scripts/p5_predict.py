import pandas as pd

from src import predict as predict
from src.features import CORE

N_SPLITS = 5
N_REPEATS = 5

customers = pd.read_parquet("data/interim/customers.parquet")
spend = customers["spend_p2"].to_numpy()

folds = predict.cross_validate(customers[CORE], spend, n_splits=N_SPLITS, n_repeats=N_REPEATS,
                               seed=0, n_jobs=-1, Ks=range(1, 11), n_init=3)
folds.to_csv("tables/p5_cv_folds_b.csv", index=False)

summary = folds.groupby("model")[["rmse", "r2", "spearman", "top10_capture"]].agg(["mean", "std"])
summary.to_csv("tables/p5_cv_summary_b.csv")

# Paired comparisons with the corrected t-test
pairs = [("segments_gmm", "rfm_bins"), ("segments_gmm", "raw"), ("raw_segments", "raw"),
         ("rfm_bins", "raw"), ("segments_km", "rfm_bins")]
comparisons = []
for metric in ["rmse", "spearman", "top10_capture"]:
    for a, b in pairs:
        comparisons.append(predict.corrected_comparison(folds, metric, a, b))
pd.DataFrame(comparisons).to_csv("tables/p5_comparisons_b.csv", index=False)
print(summary.round(4).to_string())
