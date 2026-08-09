"""
Gap-fill the seeded transaction data from the last existing date up to
today, WITHOUT touching or duplicating anything already in the CSVs or
the DB.

Reuses the same generation logic/weights/distributions as the original
seed_data.py, but:
  - constrains dates to [last_existing_date + 1, today] instead of the
    full trailing year
  - scales row counts proportionally to the gap size instead of using
    the original full-year constants
  - continues the TXN ID counter from the existing max instead of
    restarting at 1
  - APPENDS to the existing CSVs (does not overwrite)
  - writes the newly-generated rows to separate "gapfill" CSVs too, so
    load_gapfill_to_db() can insert ONLY the new rows into Postgres
    without re-inserting anything already loaded

Run:
    python scripts/gapfill_seed_data.py            # generate + append to CSVs
    python scripts/gapfill_seed_data.py --load-db  # also load new rows to Postgres
"""

import sys
import random
import argparse
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

SEED = 42
random.seed(SEED)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

# ---- same reference data/weights as the original generator ----

MERCHANTS = [
    ["Swiggy", "Bangalore", "Food & Dining"],
    ["Zomato", "Gurgaon", "Food & Dining"],
    ["Starbucks", "Mumbai", "Food & Dining"],
    ["McDonald's", "Mumbai", "Food & Dining"],
    ["KFC", "Bangalore", "Food & Dining"],
    ["Domino's", "Noida", "Food & Dining"],
    ["Barbeque Nation", "Bangalore", "Food & Dining"],
    ["Amazon India", "Bangalore", "Shopping & E-commerce"],
    ["Flipkart", "Bangalore", "Shopping & E-commerce"],
    ["Myntra", "Bangalore", "Shopping & E-commerce"],
    ["Ajio", "Mumbai", "Shopping & E-commerce"],
    ["Tata CLiQ", "Mumbai", "Shopping & E-commerce"],
    ["Nykaa", "Mumbai", "Shopping & E-commerce"],
    ["Croma", "Mumbai", "Shopping & E-commerce"],
    ["Reliance Digital", "Mumbai", "Shopping & E-commerce"],
    ["Zara", "Mumbai", "Shopping & E-commerce"],
    ["Decathlon", "Bangalore", "Shopping & E-commerce"],
    ["MakeMyTrip", "Gurgaon", "Travel & Hotels"],
    ["EaseMyTrip", "New Delhi", "Travel & Hotels"],
    ["Yatra", "Gurgaon", "Travel & Hotels"],
    ["Air India", "New Delhi", "Travel & Hotels"],
    ["IndiGo", "Gurgaon", "Travel & Hotels"],
    ["Taj Hotels", "Mumbai", "Travel & Hotels"],
    ["Blinkit", "Gurgaon", "Grocery"],
    ["Zepto", "Mumbai", "Grocery"],
    ["Swiggy Instamart", "Bangalore", "Grocery"],
    ["BigBasket", "Bangalore", "Grocery"],
    ["DMart", "Mumbai", "Grocery"],
    ["Reliance Smart", "Mumbai", "Grocery"],
    ["Uber", "Bangalore", "Transportation"],
    ["Ola", "Bangalore", "Transportation"],
    ["Rapido", "Bangalore", "Transportation"],
    ["Namma Yatri", "Bangalore", "Transportation"],
    ["Amazon Pay", "Bangalore", "Utilities, Rent & Insurance"],
    ["Paytm", "Noida", "Utilities, Rent & Insurance"],
    ["Jio", "Mumbai", "Utilities, Rent & Insurance"],
    ["Airtel", "New Delhi", "Utilities, Rent & Insurance"],
    ["LIC", "Mumbai", "Utilities, Rent & Insurance"],
    ["HDFC ERGO", "Mumbai", "Utilities, Rent & Insurance"],
    ["BookMyShow", "Mumbai", "Entertainment"],
    ["Netflix", "Los Gatos", "Entertainment"],
    ["Disney+ Hotstar", "Mumbai", "Entertainment"],
    ["IndianOil", "New Delhi", "Fuel"],
    ["HPCL", "Mumbai", "Fuel"],
    ["BPCL", "Mumbai", "Fuel"],
    ["Apollo Pharmacy", "Chennai", "Healthcare"],
    ["Apollo Hospitals", "Chennai", "Healthcare"],
    ["MedPlus", "Hyderabad", "Healthcare"],
    ["Practo", "Bangalore", "Healthcare"],
    ["Udemy", "San Francisco", "Education"],
    ["Coursera", "Mountain View", "Education"],
    ["Unacademy", "Bangalore", "Education"],
    ["BYJU'S", "Bangalore", "Education"],
]

CATEGORY_WEIGHTS = {
    "Shopping & E-commerce": 25, "Food & Dining": 22, "Grocery": 15,
    "Transportation": 10, "Utilities, Rent & Insurance": 8, "Fuel": 7,
    "Entertainment": 5, "Travel & Hotels": 4, "Healthcare": 3, "Education": 1,
}

AMOUNT_RANGES = {
    "Food & Dining": (100, 2000), "Shopping & E-commerce": (300, 50000),
    "Travel & Hotels": (1500, 60000), "Grocery": (200, 5000),
    "Transportation": (50, 2000), "Fuel": (300, 5000),
    "Entertainment": (149, 2000), "Utilities, Rent & Insurance": (200, 25000),
    "Healthcare": (300, 15000), "Education": (500, 25000),
}

MERCHANT_WEIGHTS = {
    "Food & Dining": {"Swiggy": 40, "Zomato": 30, "Starbucks": 8, "McDonald's": 7, "Domino's": 7, "KFC": 5, "Barbeque Nation": 3},
    "Shopping & E-commerce": {"Amazon India": 35, "Flipkart": 25, "Myntra": 10, "Ajio": 8, "Nykaa": 5, "Tata CLiQ": 5, "Croma": 4, "Reliance Digital": 4, "Decathlon": 2, "Zara": 2},
    "Travel & Hotels": {"MakeMyTrip": 30, "IndiGo": 25, "Air India": 15, "EaseMyTrip": 10, "Yatra": 10, "Taj Hotels": 10},
    "Grocery": {"Blinkit": 30, "Zepto": 25, "Swiggy Instamart": 20, "BigBasket": 15, "DMart": 5, "Reliance Smart": 5},
    "Transportation": {"Uber": 40, "Ola": 35, "Rapido": 20, "Namma Yatri": 5},
    "Utilities, Rent & Insurance": {"Amazon Pay": 25, "Paytm": 25, "Jio": 15, "Airtel": 15, "LIC": 10, "HDFC ERGO": 10},
    "Entertainment": {"Netflix": 40, "Disney+ Hotstar": 30, "BookMyShow": 30},
    "Fuel": {"IndianOil": 40, "HPCL": 30, "BPCL": 30},
    "Healthcare": {"Apollo Pharmacy": 40, "MedPlus": 30, "Apollo Hospitals": 20, "Practo": 10},
    "Education": {"Udemy": 35, "Coursera": 30, "Unacademy": 20, "BYJU'S": 15},
}

SPECIAL_MERCHANT_AMOUNTS = {
    "Netflix": [149, 199, 499, 649], "Disney+ Hotstar": [299, 499, 899, 1499],
    "BookMyShow": [250, 400, 600, 800, 1200], "Jio": [199, 299, 399, 599, 999],
    "Airtel": [199, 299, 399, 599, 999], "Amazon Prime": [299, 1499],
    "Coursera": [3999, 4999, 6999], "Udemy": [499, 799, 999, 1499],
}

DECLINE_CODES = [
    {"decline_code": "05", "category": "Do Not Honor", "recommendation": "Please contact the card issuer."},
    {"decline_code": "51", "category": "Insufficient Credit Limit", "recommendation": "Reduce amount or make a payment and retry."},
    {"decline_code": "57", "category": "Transaction Not Permitted", "recommendation": "Enable transaction type and retry."},
    {"decline_code": "54", "category": "Expired Card", "recommendation": "Use a valid card or renew the card."},
    {"decline_code": "91", "category": "Issuer Unavailable", "recommendation": "Retry after some time."},
    {"decline_code": "62", "category": "Restricted Card", "recommendation": "Contact issuer for card restrictions."},
    {"decline_code": "65", "category": "Velocity Limit Exceeded", "recommendation": "Retry later or contact issuer."},
    {"decline_code": "14", "category": "Invalid Card Number", "recommendation": "Verify card details and retry."},
    {"decline_code": "R1", "category": "OTP Failure", "recommendation": "Retry transaction with correct OTP."},
    {"decline_code": "R2", "category": "ACS Timeout", "recommendation": "Retry after some time."},
    {"decline_code": "R3", "category": "ACS Unavailable", "recommendation": "Retry later."},
    {"decline_code": "R4", "category": "Authentication Abandoned", "recommendation": "Complete authentication and retry."},
    {"decline_code": "R5", "category": "3DS Rejected", "recommendation": "Contact issuer."},
]

AUTH_DECLINE_REASONS = [
    {"decline_reason": "OTP Failure", "acs_status": "N", "decline_code": "R1", "weight": 30},
    {"decline_reason": "ACS Timeout", "acs_status": "U", "decline_code": "R2", "weight": 30},
    {"decline_reason": "ACS Unavailable", "acs_status": "U", "decline_code": "R3", "weight": 15},
    {"decline_reason": "Authentication Abandoned", "acs_status": "A", "decline_code": "R4", "weight": 20},
    {"decline_reason": "3DS Rejected", "acs_status": "R", "decline_code": "R5", "weight": 5},
]

AUTHORIZATION_DECLINE_REASONS = [
    {"decline_code": "05", "weight": 35}, {"decline_code": "51", "weight": 25},
    {"decline_code": "91", "weight": 15}, {"decline_code": "65", "weight": 10},
    {"decline_code": "62", "weight": 5}, {"decline_code": "57", "weight": 5},
    {"decline_code": "54", "weight": 3}, {"decline_code": "14", "weight": 2},
]

# Original constants were sized for a 365-day window (1200/250/250).
# Scale proportionally to whatever gap we're actually filling.
FULL_YEAR_DAYS = 365
FULL_YEAR_SUCCESSFUL = 1200
FULL_YEAR_AUTH_DECLINES = 250
FULL_YEAR_AUTHZ_DECLINES = 250
CREDIT_PERCENTAGE = 0.03
REFUND_PERCENTAGE = 0.70
CASHBACK_PERCENTAGE = 0.25
DISPUTE_REVERSAL_PERCENTAGE = 0.05


def weighted_choice(weight_dict):
    items = list(weight_dict.keys())
    weights = list(weight_dict.values())
    return random.choices(items, weights=weights, k=1)[0]


def get_random_amount(category, merchant_name=None):
    if merchant_name and merchant_name in SPECIAL_MERCHANT_AMOUNTS:
        return random.choice(SPECIAL_MERCHANT_AMOUNTS[merchant_name])
    min_amt, max_amt = AMOUNT_RANGES[category]
    return round(random.triangular(min_amt, max_amt, (min_amt + max_amt) / 3), 2)


def choose_category():
    categories = list(CATEGORY_WEIGHTS.keys())
    weights = list(CATEGORY_WEIGHTS.values())
    return random.choices(categories, weights=weights, k=1)[0]


def get_posting_date(transaction_date, gap_end):
    lag = random.randint(0, 4)
    posting = transaction_date + timedelta(days=lag)
    # don't let posting date land in the future
    return min(posting, gap_end)


def get_transaction_description(merchant, city):
    return f"{merchant.upper()} {city.upper()}"


def get_gap_bounds():
    """Determine [start, end] date range that's actually missing."""
    existing_path = DATA_DIR / "successful_transactions.csv"
    if not existing_path.exists():
        print(f"ERROR: {existing_path} not found. Run this from a repo with existing seed CSVs.")
        sys.exit(1)

    existing = pd.read_csv(existing_path, parse_dates=["Date"])
    last_date = existing["Date"].max().date()
    today = datetime.now().date()

    if last_date >= today:
        print(f"Nothing to gap-fill: last existing date ({last_date}) is already >= today ({today}).")
        sys.exit(0)

    gap_start = last_date + timedelta(days=1)
    gap_days = (today - gap_start).days + 1
    print(f"Gap detected: {gap_start} to {today} ({gap_days} days)")
    return gap_start, today, gap_days


def get_max_txn_counter():
    """Find the highest existing TXN###### number so new IDs don't collide."""
    existing_path = DATA_DIR / "successful_transactions.csv"
    existing = pd.read_csv(existing_path)
    if "Transaction ID" not in existing.columns:
        # original successful_transactions.csv as written by seed_data.py
        # doesn't actually persist "Transaction ID" as a column (dropped
        # before to_csv) -- if that's the case here too, start fresh from
        # a safely-high number to avoid any possible collision.
        print("WARNING: no 'Transaction ID' column found in existing CSV; "
              "starting counter at 900000 to avoid any collision risk.")
        return 900000
    nums = existing["Transaction ID"].str.extract(r"TXN(\d+)")[0].dropna().astype(int)
    return int(nums.max()) if len(nums) else 0


def gen_random_date_in_range(start, end):
    span = (end - start).days
    return start + timedelta(days=random.randint(0, span))


def generate_debit_transaction(gap_start, gap_end, counter):
    category = choose_category()
    merchant_name = weighted_choice(MERCHANT_WEIGHTS[category])
    merchant_row = next(m for m in MERCHANTS if m[0] == merchant_name)
    merchant_city = merchant_row[1]

    transaction_date = gen_random_date_in_range(gap_start, gap_end)
    posting_date = get_posting_date(transaction_date, gap_end)
    amount = get_random_amount(category, merchant_name)

    txn_id = f"TXN{counter:06d}"

    return {
        "Transaction ID": txn_id,
        "Date": transaction_date,
        "Transaction Description": get_transaction_description(merchant_name, merchant_city),
        "Merchant Category": category,
        "Amount": amount,
        "Type": "Dr",
        "Posting Date": posting_date,
    }


def generate_gap_declines(count, gap_start, gap_end, kind):
    rows = []
    for _ in range(count):
        category = choose_category()
        merchant_name = weighted_choice(MERCHANT_WEIGHTS[category])
        date = gen_random_date_in_range(gap_start, gap_end)
        amount = get_random_amount(category, merchant_name)

        if kind == "auth":
            reason = random.choices(
                AUTH_DECLINE_REASONS,
                weights=[r["weight"] for r in AUTH_DECLINE_REASONS], k=1
            )[0]
            mapping = next(c for c in DECLINE_CODES if c["decline_code"] == reason["decline_code"])
            rows.append({
                "Date": date, "Amount": amount, "Merchant": merchant_name,
                "Decline Reason": reason["decline_reason"], "ACS": reason["acs_status"],
                "Decline Code": reason["decline_code"], "Category": mapping["category"],
                "Recommendation": mapping["recommendation"],
            })
        else:
            decline = random.choices(
                AUTHORIZATION_DECLINE_REASONS,
                weights=[r["weight"] for r in AUTHORIZATION_DECLINE_REASONS], k=1
            )[0]
            mapping = next(c for c in DECLINE_CODES if c["decline_code"] == decline["decline_code"])
            rows.append({
                "Date": date, "Amount": amount, "Merchant": merchant_name,
                "Decline Reason": mapping["category"], "ACS": None,
                "Decline Code": mapping["decline_code"], "Category": mapping["category"],
                "Recommendation": mapping["recommendation"],
            })
    return pd.DataFrame(rows)


def generate_gap_credits(debit_rows, gap_end):
    total_credits = max(1, int(len(debit_rows) * CREDIT_PERCENTAGE))
    refund_count = round(total_credits * REFUND_PERCENTAGE)
    cashback_count = round(total_credits * CASHBACK_PERCENTAGE)
    dispute_count = total_credits - refund_count - cashback_count

    sample_size = min(refund_count + dispute_count, len(debit_rows))
    eligible = random.sample(debit_rows, sample_size) if sample_size else []
    refund_txns = eligible[:refund_count]
    dispute_txns = eligible[refund_count:]

    credits = []
    for txn in refund_txns:
        refund_date = min(txn["Date"] + timedelta(days=random.randint(1, 7)), gap_end)
        refund_posting = min(refund_date + timedelta(days=random.randint(0, 2)), gap_end)
        credits.append({
            "Date": refund_date, "Transaction Description": txn["Transaction Description"] + " REFUND",
            "Merchant Category": txn["Merchant Category"], "Amount": txn["Amount"],
            "Type": "Cr", "Posting Date": refund_posting,
        })
    for txn in dispute_txns:
        dispute_date = min(txn["Date"] + timedelta(days=random.randint(7, 30)), gap_end)
        credits.append({
            "Date": dispute_date, "Transaction Description": "DISPUTE REVERSAL",
            "Merchant Category": txn["Merchant Category"], "Amount": txn["Amount"],
            "Type": "Cr", "Posting Date": dispute_date,
        })
    for i in range(cashback_count):
        cb_date = gen_random_date_in_range(gap_end - timedelta(days=min(28, (gap_end - gap_end).days + 28)), gap_end) \
            if False else gen_random_date_in_range(max(gap_end - timedelta(days=28), gap_end - timedelta(days=1)), gap_end)
        cb_amount = round(random.triangular(50, 1000, 200), 2)
        credits.append({
            "Date": cb_date, "Transaction Description": "CASHBACK CREDIT",
            "Merchant Category": "Cashback", "Amount": cb_amount,
            "Type": "Cr", "Posting Date": cb_date,
        })
    return credits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--load-db", action="store_true",
                         help="Skip generation, just load the existing *_gapfill.csv files into Postgres")
    parser.add_argument("--generate-and-load", action="store_true",
                         help="Generate new gapfill CSVs AND load them, in one step")
    args = parser.parse_args()

    if args.load_db and not args.generate_and_load:
        # CSVs were already generated in a prior run -- just load them.
        load_gapfill_to_db()
        return

    gap_start, gap_end, gap_days = get_gap_bounds()
    scale = gap_days / FULL_YEAR_DAYS
    n_successful = max(1, round(FULL_YEAR_SUCCESSFUL * scale))
    n_auth = max(1, round(FULL_YEAR_AUTH_DECLINES * scale))
    n_authz = max(1, round(FULL_YEAR_AUTHZ_DECLINES * scale))

    print(f"Generating ~{n_successful} successful txns, {n_auth} auth declines, "
          f"{n_authz} authz declines for the {gap_days}-day gap.")

    counter_start = get_max_txn_counter() + 1
    debit_rows = []
    for i in range(n_successful):
        debit_rows.append(generate_debit_transaction(gap_start, gap_end, counter_start + i))

    credit_rows = generate_gap_credits(debit_rows, gap_end)

    all_new_txns = debit_rows + credit_rows
    all_new_txns.sort(key=lambda x: (x["Date"], x["Posting Date"]))

    new_txns_df = pd.DataFrame([
        {
            "Date": t["Date"], "Transaction Description": t["Transaction Description"],
            "Merchant Category": t["Merchant Category"], "Amount": t["Amount"],
            "Type": t["Type"], "Posting Date": t["Posting Date"],
        }
        for t in all_new_txns
    ])

    new_auth_df = generate_gap_declines(n_auth, gap_start, gap_end, "auth")
    new_authz_df = generate_gap_declines(n_authz, gap_start, gap_end, "authz")

    # write gapfill-only files (for clean DB loading) + append to the
    # main CSVs (for consistency with anyone reading the CSVs directly)
    gapfill_txns_path = DATA_DIR / "successful_transactions_gapfill.csv"
    gapfill_auth_path = DATA_DIR / "authentication_declines_gapfill.csv"
    gapfill_authz_path = DATA_DIR / "authorization_declines_gapfill.csv"

    new_txns_df.to_csv(gapfill_txns_path, index=False)
    new_auth_df.to_csv(gapfill_auth_path, index=False)
    new_authz_df.to_csv(gapfill_authz_path, index=False)

    new_txns_df.to_csv(DATA_DIR / "successful_transactions.csv", mode="a", header=False, index=False)
    new_auth_df.to_csv(DATA_DIR / "authentication_declines.csv", mode="a", header=False, index=False)
    new_authz_df.to_csv(DATA_DIR / "authorization_declines.csv", mode="a", header=False, index=False)

    print(f"Appended {len(new_txns_df)} transaction rows, {len(new_auth_df)} auth declines, "
          f"{len(new_authz_df)} authz declines.")
    print(f"Gapfill-only copies written to *_gapfill.csv for DB loading.")

    if args.generate_and_load:
        load_gapfill_to_db()


def load_gapfill_to_db():
    """Load ONLY the newly-generated gapfill rows into Postgres --
    never re-runs the full loader, which would duplicate everything
    already in the DB."""
    from sqlalchemy import create_engine
    import os
    from dotenv import load_dotenv

    load_dotenv()
    engine = create_engine(os.getenv("DATABASE_URL"))

    column_mappings = {
        "successful_transactions_gapfill.csv": ("successful_transactions", {
            "Date": "transaction_date", "Transaction Description": "transaction_description",
            "Merchant Category": "merchant_category", "Amount": "amount",
            "Type": "transaction_type", "Posting Date": "posting_date",
        }),
        "authentication_declines_gapfill.csv": ("authentication_declines", {
            "Date": "decline_date", "Amount": "amount", "Merchant": "merchant",
            "Decline Reason": "decline_reason", "ACS": "acs_status",
            "Decline Code": "decline_code", "Category": "category",
            "Recommendation": "recommendation",
        }),
        "authorization_declines_gapfill.csv": ("authorization_declines", {
            "Date": "decline_date", "Amount": "amount", "Merchant": "merchant",
            "Decline Reason": "decline_reason", "Decline Code": "decline_code",
            "Category": "category", "Recommendation": "recommendation",
        }),
    }

    for csv_name, (table_name, mapping) in column_mappings.items():
        path = DATA_DIR / csv_name
        if not path.exists():
            print(f"Skipping {csv_name} -- not found (run without --load-db first).")
            continue
        df = pd.read_csv(path)
        df = df.rename(columns=mapping)
        if table_name == "authorization_declines" and "ACS" in df.columns:
            df = df.drop(columns=["ACS"])
        df.to_sql(table_name, engine, if_exists="append", index=False)
        print(f"Loaded {len(df)} NEW rows into {table_name}")


if __name__ == "__main__":
    main()
