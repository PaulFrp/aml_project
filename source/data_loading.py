# Loading and cleaning of the Online Retail II dataset (UCI)
import pandas as pd

DATA_PATH = "online+retail+ii/online_retail_II.xlsx"

# Period 1 = Dec 2009 to Nov 2010, period 2 = Dec 2010 to Nov 2011
P1_START = pd.Timestamp("2009-12-01")
P1_END = pd.Timestamp("2010-12-01")
P2_START = pd.Timestamp("2010-12-01")
P2_END = pd.Timestamp("2011-12-01")

# Not real products (postage, fees, discounts, tests...)
NON_PRODUCT_CODES = ["POST", "DOT", "C2", "C3", "M", "m", "D", "S",
                     "BANK CHARGES", "AMAZONFEE", "CRUK", "ADJUST", "ADJUST2",
                     "B", "TEST001", "TEST002", "PADS", "GIFT"]


def load_raw():
    """Read the two sheets of the Excel file and put them in one dataframe."""
    types = {"Invoice": str, "StockCode": str}
    df1 = pd.read_excel(DATA_PATH, sheet_name=0, dtype=types)
    df2 = pd.read_excel(DATA_PATH, sheet_name=1, dtype=types)

    # The first 9 days of December 2010 are in both so delete 
    df1 = df1[df1["InvoiceDate"] < P2_START]

    return pd.concat([df1, df2], ignore_index=True)


def clean(df, drop_duplicates=True):
    """Clean the data. Returns the purchases, the returns and a summary table."""
    log = []

    def add_log(step):
        log.append({"step": step,
                    "rows": len(df),
                    "customers": df["Customer ID"].nunique()})

    add_log("raw data")

    # Keep only the two full years
    df = df[(df["InvoiceDate"] >= P1_START) & (df["InvoiceDate"] < P2_END)]
    add_log("keep the two years")

    # get customer ID
    df = df.dropna(subset=["Customer ID"])
    df["Customer ID"] = df["Customer ID"].astype(int)
    add_log("drop missing customer ID")

    if drop_duplicates:
        df = df.drop_duplicates()
        add_log("drop duplicates")

    # Remove not real products
    codes = df["StockCode"].str.strip()
    df = df[~codes.isin(NON_PRODUCT_CODES) & ~codes.str.startswith("gift_")]
    add_log("drop non-product codes")

    # Invoices starting with "C" are cancellations
    is_return = df["Invoice"].str.startswith("C")
    returns = df[is_return].copy()
    returns["value"] = (returns["Quantity"] * returns["Price"]).abs()
    df = df[~is_return]

    # Invoices starting with "A" are debt adjustments
    df = df[~df["Invoice"].str.startswith("A")]
    add_log("remove cancellations and bad debt")

    df = df[(df["Quantity"] > 0) & (df["Price"] > 0)].copy()
    add_log("drop quantity or price <= 0")

    df["value"] = df["Quantity"] * df["Price"]

    return df.reset_index(drop=True), returns.reset_index(drop=True), pd.DataFrame(log)


if __name__ == "__main__":
    raw = load_raw()
    purchases, returns, log = clean(raw)
    print(log)
