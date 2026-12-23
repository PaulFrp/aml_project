# STOP FORGETTING THE -m !!!!!!!
# clean transactions and build the customer table.
from src import data_loading as dl
from src import features

raw = dl.load_raw()
purchases, returns, log = dl.clean(raw)
log.to_csv("tables/cleaning_log.csv", index=False)
print(log)

# Features from 1 and spending from 2 
customers = features.build_features(purchases, returns, dl.P1_START, dl.P1_END)
customers["spend_p2"] = features.build_outcome(purchases, customers.index, dl.P2_START, dl.P2_END)
customers.to_parquet("data/interim/customers.parquet")
print(customers.describe().T.round(2))

purchases["Description"] = purchases["Description"].astype(str)
returns["Description"] = returns["Description"].astype(str)
purchases.to_parquet("data/interim/purchases.parquet", index=False)
returns.to_parquet("data/interim/returns.parquet", index=False)
