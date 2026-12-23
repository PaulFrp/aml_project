import pandas as pd

CORE = ["recency", "frequency", "monetary"]
# Wider set for testing later
EXT_ALL = CORE + ["variety", "return_count"]

ONE_DAY = pd.Timedelta(days=1)

def keep_period(df, start, end):
    return df[(df["InvoiceDate"] >= start) & (df["InvoiceDate"] < end)]


def build_features(purchases, returns, start, end):
    """One row per customer who bought something between start and end"""
    p = keep_period(purchases, start, end)
    r = keep_period(returns, start, end)

    # One row per invoice
    invoices = p.groupby(["Customer ID", "Invoice"]).agg(
        date=("InvoiceDate", "min"), value=("value", "sum")).reset_index()
    per_customer = invoices.groupby("Customer ID")
    first_order = per_customer["date"].min()
    last_order = per_customer["date"].max()

    f = pd.DataFrame()
    f["frequency"] = per_customer["Invoice"].nunique()
    f["monetary"] = per_customer["value"].sum()
    # Days since the last order
    f["recency"] = (end - last_order) / ONE_DAY
    f["tenure"] = (end - first_order) / ONE_DAY
    f["avg_basket"] = f["monetary"] / f["frequency"]
    f["variety"] = p.groupby("Customer ID")["StockCode"].nunique()

    # Average number of days between two orders
    span = (last_order - first_order) / ONE_DAY
    f["mean_gap"] = (span / (f["frequency"] - 1)).where(f["frequency"] >= 2)

    # Returns
    f["returned_value"] = r.groupby("Customer ID")["value"].sum()
    f["returned_value"] = f["returned_value"].fillna(0.0)
    f["return_count"] = r.groupby("Customer ID")["Invoice"].nunique()
    f["return_count"] = f["return_count"].fillna(0).astype(int)
    f["return_rate"] = (f["returned_value"] / f["monetary"]).clip(upper=1.0)

    # trying to categorize wholesale customers 
    f["max_line_qty"] = p.groupby("Customer ID")["Quantity"].max()
    f["units_per_line"] = p.groupby("Customer ID")["Quantity"].mean()

    # Most frequent country
    f["country"] = p.groupby("Customer ID")["Country"].agg(lambda s: s.mode().iloc[0])

    f.index.name = "customer_id"
    return f


def build_outcome(purchases, customers, start, end):
    """Total spend between start and end for each customer (0 if nothing)."""
    p = keep_period(purchases, start, end)
    spend = p.groupby("Customer ID")["value"].sum()
    return spend.reindex(customers, fill_value=0.0).rename("spend_p2")
