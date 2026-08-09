import pandas as pd
from sqlalchemy import create_engine
from pathlib import Path
import os
from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")

engine = create_engine(DATABASE_URL)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

COLUMN_MAPPINGS = {
    "successful_transactions": {
        "Date": "transaction_date",
        "Transaction Description": "transaction_description",
        "Merchant Category": "merchant_category",
        "Amount": "amount",
        "Type": "transaction_type",
        "Posting Date": "posting_date"
    },

    "authentication_declines": {
        "Date": "decline_date",
        "Amount": "amount",
        "Merchant": "merchant",
        "Decline Reason": "decline_reason",
        "ACS": "acs_status",
        "Decline Code": "decline_code",
        "Category": "category",
        "Recommendation": "recommendation"
    },

    "authorization_declines": {
        "Date": "decline_date",
        "Amount": "amount",
        "Merchant": "merchant",
        "Decline Reason": "decline_reason",
        "Decline Code": "decline_code",
        "Category": "category",
        "Recommendation": "recommendation"
    },

    "merchant_details": {},

    "decline_code_mapping": {}
}


def load_csv_to_table(
    csv_file,
    table_name
):
    df = pd.read_csv(
        
        DATA_DIR / csv_file
    )

    if table_name in COLUMN_MAPPINGS:
        df = df.rename(
            columns=COLUMN_MAPPINGS[table_name]
        )
        if table_name == "authorization_declines":
            if "ACS" in df.columns:
                df = df.drop(columns=["ACS"])
    
    print(f"Loaded {len(df)} rows into {table_name}")

    df.to_sql(
        table_name,
        engine,
        if_exists="append",
        index=False
    )

    print(
        f"Loaded {len(df)} rows into {table_name}"
    )


def main():

    load_csv_to_table(
        "successful_transactions.csv",
        "successful_transactions"
    )

    load_csv_to_table(
        "authentication_declines.csv",
        "authentication_declines"
    )

    load_csv_to_table(
        "authorization_declines.csv",
        "authorization_declines"
    )

    load_csv_to_table(
        "merchant_details.csv",
        "merchant_details"
    )

    load_csv_to_table(
        "decline_code_mapping.csv",
        "decline_code_mapping"
    )


if __name__ == "__main__":
    main()