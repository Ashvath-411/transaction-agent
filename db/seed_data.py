import pandas as pd
import random
from datetime import datetime, timedelta
from pathlib import Path

SEED = 42
random.seed(SEED)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
transaction_counter = 1


DECLINE_CODES = [
    {
        "decline_code": "05",
        "category": "Do Not Honor",
        "recommendation": "Please contact the card issuer."
    },
    {
        "decline_code": "51",
        "category": "Insufficient Credit Limit",
        "recommendation": "Reduce amount or make a payment and retry."
    },
    {
        "decline_code": "57",
        "category": "Transaction Not Permitted",
        "recommendation": "Enable transaction type and retry."
    },
    {
        "decline_code": "54",
        "category": "Expired Card",
        "recommendation": "Use a valid card or renew the card."
    },
    {
        "decline_code": "91",
        "category": "Issuer Unavailable",
        "recommendation": "Retry after some time."
    },
    {
        "decline_code": "62",
        "category": "Restricted Card",
        "recommendation": "Contact issuer for card restrictions."
    },
    {
        "decline_code": "65",
        "category": "Velocity Limit Exceeded",
        "recommendation": "Retry later or contact issuer."
    },
    {
        "decline_code": "14",
        "category": "Invalid Card Number",
        "recommendation": "Verify card details and retry."
    },
    {
        "decline_code": "R1",
        "category": "OTP Failure",
        "recommendation": "Retry transaction with correct OTP."
    },
    {
        "decline_code": "R2",
        "category": "ACS Timeout",
        "recommendation": "Retry after some time."
    },
    {
        "decline_code": "R3",
        "category": "ACS Unavailable",
        "recommendation": "Retry later."
    },
    {
        "decline_code": "R4",
        "category": "Authentication Abandoned",
        "recommendation": "Complete authentication and retry."
    },
    {
        "decline_code": "R5",
        "category": "3DS Rejected",
        "recommendation": "Contact issuer."
    }
]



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
    ["BYJU'S", "Bangalore", "Education"]
]



CATEGORY_WEIGHTS = {
    "Shopping & E-commerce": 25,
    "Food & Dining": 22,
    "Grocery": 15,
    "Transportation": 10,
    "Utilities, Rent & Insurance": 8,
    "Fuel": 7,
    "Entertainment": 5,
    "Travel & Hotels": 4,
    "Healthcare": 3,
    "Education": 1
}



AMOUNT_RANGES = {
    "Food & Dining": (100, 2000),
    "Shopping & E-commerce": (300, 50000),
    "Travel & Hotels": (1500, 60000),
    "Grocery": (200, 5000),
    "Transportation": (50, 2000),
    "Fuel": (300, 5000),
    "Entertainment": (149, 2000),
    "Utilities, Rent & Insurance": (200, 25000),
    "Healthcare": (300, 15000),
    "Education": (500, 25000)
}

MERCHANT_WEIGHTS = {
    "Food & Dining": {
        "Swiggy": 40,
        "Zomato": 30,
        "Starbucks": 8,
        "McDonald's": 7,
        "Domino's": 7,
        "KFC": 5,
        "Barbeque Nation": 3
    },

    "Shopping & E-commerce": {
        "Amazon India": 35,
        "Flipkart": 25,
        "Myntra": 10,
        "Ajio": 8,
        "Nykaa": 5,
        "Tata CLiQ": 5,
        "Croma": 4,
        "Reliance Digital": 4,
        "Decathlon": 2,
        "Zara": 2
    },

    "Travel & Hotels": {
        "MakeMyTrip": 30,
        "IndiGo": 25,
        "Air India": 15,
        "EaseMyTrip": 10,
        "Yatra": 10,
        "Taj Hotels": 10
    },

    "Grocery": {
        "Blinkit": 30,
        "Zepto": 25,
        "Swiggy Instamart": 20,
        "BigBasket": 15,
        "DMart": 5,
        "Reliance Smart": 5
    },

    "Transportation": {
        "Uber": 40,
        "Ola": 35,
        "Rapido": 20,
        "Namma Yatri": 5
    },

    "Utilities, Rent & Insurance": {
        "Amazon Pay": 25,
        "Paytm": 25,
        "Jio": 15,
        "Airtel": 15,
        "LIC": 10,
        "HDFC ERGO": 10
    },

    "Entertainment": {
        "Netflix": 40,
        "Disney+ Hotstar": 30,
        "BookMyShow": 30
    },

    "Fuel": {
        "IndianOil": 40,
        "HPCL": 30,
        "BPCL": 30
    },

    "Healthcare": {
        "Apollo Pharmacy": 40,
        "MedPlus": 30,
        "Apollo Hospitals": 20,
        "Practo": 10
    },

    "Education": {
        "Udemy": 35,
        "Coursera": 30,
        "Unacademy": 20,
        "BYJU'S": 15
    }
}

SPECIAL_MERCHANT_AMOUNTS = {
    "Netflix": [149, 199, 499, 649],
    "Disney+ Hotstar": [299, 499, 899, 1499],
    "BookMyShow": [250, 400, 600, 800, 1200],

    "Jio": [199, 299, 399, 599, 999],
    "Airtel": [199, 299, 399, 599, 999],

    "Amazon Prime": [299, 1499],
    "Coursera": [3999, 4999, 6999],
    "Udemy": [499, 799, 999, 1499]
}

AUTH_DECLINE_REASONS = [
    {
        "decline_reason": "OTP Failure",
        "acs_status": "N",
        "decline_code": "R1",
        "weight": 30
    },
    {
        "decline_reason": "ACS Timeout",
        "acs_status": "U",
        "decline_code": "R2",
        "weight": 30
    },
    {
        "decline_reason": "ACS Unavailable",
        "acs_status": "U",
        "decline_code": "R3",
        "weight": 15
    },
    {
        "decline_reason": "Authentication Abandoned",
        "acs_status": "A",
        "decline_code": "R4",
        "weight": 20
    },
    {
        "decline_reason": "3DS Rejected",
        "acs_status": "R",
        "decline_code": "R5",
        "weight": 5
    }
]

AUTHORIZATION_DECLINE_REASONS = [
    {
        "decline_code": "05",
        "weight": 35
    },
    {
        "decline_code": "51",
        "weight": 25
    },
    {
        "decline_code": "91",
        "weight": 15
    },
    {
        "decline_code": "65",
        "weight": 10
    },
    {
        "decline_code": "62",
        "weight": 5
    },
    {
        "decline_code": "57",
        "weight": 5
    },
    {
        "decline_code": "54",
        "weight": 3
    },
    {
        "decline_code": "14",
        "weight": 2
    }
]

#constants
NUM_SUCCESSFUL_TRANSACTIONS = 1200
NUM_AUTH_DECLINES = 250
NUM_AUTHZ_DECLINES = 250

CREDIT_PERCENTAGE = 0.03

#credit consts
REFUND_PERCENTAGE = 0.70
CASHBACK_PERCENTAGE = 0.25
DISPUTE_REVERSAL_PERCENTAGE = 0.05


def weighted_choice(weight_dict):
    items = list(weight_dict.keys())
    weights = list(weight_dict.values())

    return random.choices(
        items,
        weights=weights,
        k=1
    )[0]


def get_random_amount(category, merchant_name=None):

    if (
        merchant_name
        and merchant_name in SPECIAL_MERCHANT_AMOUNTS
    ):
        return random.choice(
            SPECIAL_MERCHANT_AMOUNTS[merchant_name]
        )

    min_amt, max_amt = AMOUNT_RANGES[category]

    return round(
        random.triangular(
            min_amt,
            max_amt,
            (min_amt + max_amt) / 3
        ),
        2
    )


def generate_reference_data():
    decline_df = pd.DataFrame(DECLINE_CODES)

    merchant_df = pd.DataFrame(
        MERCHANTS,
        columns=[
            "merchant_name",
            "merchant_city",
            "merchant_category"
        ]
    )

    decline_df.to_csv(
        DATA_DIR / "decline_code_mapping.csv",
        index=False
    )

    merchant_df.to_csv(
        DATA_DIR / "merchant_details.csv",
        index=False
    )

    print("Reference data generated successfully")


def get_random_transaction_date():
    today = datetime.now().date()

    days_back = random.randint(0, 364)

    date = today - timedelta(days=days_back)

    seasonal_boost_months = [10, 11, 12]

    if random.random() < 0.25:
        boosted_month = random.choice(seasonal_boost_months)

        year = today.year
        if boosted_month > today.month:
            year -= 1

        day = random.randint(1, 28)

        date = datetime(year, boosted_month, day).date()

    return date


def choose_category():
    categories = list(CATEGORY_WEIGHTS.keys())
    weights = list(CATEGORY_WEIGHTS.values())

    return random.choices(
        categories,
        weights=weights,
        k=1
    )[0]

def get_posting_date(transaction_date):
    lag = random.randint(0, 4)

    return transaction_date + timedelta(days=lag)


def get_transaction_description(merchant, city):
    return f"{merchant.upper()} {city.upper()}"


def generate_debit_transaction():
    global transaction_counter
    category = choose_category()

    merchant_name = weighted_choice(
        MERCHANT_WEIGHTS[category]
    )

    merchant_row = next(
        merchant
        for merchant in MERCHANTS
        if merchant[0] == merchant_name
    )

    merchant_name = merchant_row[0]
    merchant_city = merchant_row[1]

    transaction_date = get_random_transaction_date()

    posting_date = get_posting_date(
        transaction_date
    )

    amount = get_random_amount(
        category,
        merchant_name
    )

    txn_id = f"TXN{transaction_counter:06d}"
    transaction_counter += 1

    return {
        "Transaction ID": txn_id,
        "Date": transaction_date,
        "Transaction Description":
            get_transaction_description(
                merchant_name,
                merchant_city
            ),
        "Merchant Category": category,
        "Amount": amount,
        "Type": "Dr",
        "Posting Date": posting_date
    }


def generate_refund_transactions(
    refund_transactions
):
    credits = []

    for txn in refund_transactions:

        refund_date = (
            txn["Date"]
            + timedelta(
                days=random.randint(1, 7)
            )
        )

        refund_posting_date = (
            refund_date
            + timedelta(
                days=random.randint(0, 2)
            )
        )

        credits.append(
            {
                "Transaction ID":
                    f"CR_REF_{txn['Transaction ID']}",

                "Reference Transaction ID":
                    txn["Transaction ID"],

                "Date":
                    refund_date,

                "Transaction Description":
                    txn["Transaction Description"]
                    + " REFUND",

                "Merchant Category":
                    txn["Merchant Category"],

                "Amount":
                    txn["Amount"],

                "Type":
                    "Cr",

                "Posting Date":
                    refund_posting_date
            }
        )

    return credits


def generate_cashback_transactions(
    cashback_count
):
    credits = []

    for i in range(cashback_count):

        month = random.randint(1, 12)

        year = datetime.now().year

        if month > datetime.now().month:
            year -= 1

        cashback_date = datetime(
            year,
            month,
            random.randint(25, 28)
        ).date()

        cashback_amount = round(
            random.triangular(
                50,
                1000,
                200
            ),
            2
        )

        credits.append(
            {
                "Transaction ID":
                    f"CR_CB_{i + 1:04d}",

                "Reference Transaction ID":
                    None,

                "Date":
                    cashback_date,

                "Transaction Description":
                    "CASHBACK CREDIT",

                "Merchant Category":
                    "Cashback",

                "Amount":
                    cashback_amount,

                "Type":
                    "Cr",

                "Posting Date":
                    cashback_date
            }
        )

    return credits


def generate_dispute_reversal_transactions(
    dispute_transactions
):
    credits = []

    for txn in dispute_transactions:

        dispute_date = (
            txn["Date"]
            + timedelta(
                days=random.randint(7, 30)
            )
        )

        credits.append(
            {
                "Transaction ID":
                    f"CR_DISP_{txn['Transaction ID']}",

                "Reference Transaction ID":
                    txn["Transaction ID"],

                "Date":
                    dispute_date,

                "Transaction Description":
                    "DISPUTE REVERSAL",

                "Merchant Category":
                    txn["Merchant Category"],

                "Amount":
                    txn["Amount"],

                "Type":
                    "Cr",

                "Posting Date":
                    dispute_date
            }
        )

    return credits


def generate_credit_transactions(
    debit_transactions
):
    total_credits = int(
        NUM_SUCCESSFUL_TRANSACTIONS
        * CREDIT_PERCENTAGE
    )

    refund_count = round(
        total_credits * REFUND_PERCENTAGE
    )

    cashback_count = round(
        total_credits * CASHBACK_PERCENTAGE
    )

    dispute_count = (
        total_credits
        - refund_count
        - cashback_count
    )

    eligible_transactions = random.sample(
        debit_transactions,
        refund_count + dispute_count
    )

    refund_transactions = eligible_transactions[
        :refund_count
    ]

    dispute_transactions = eligible_transactions[
        refund_count:
    ]

    credits = []

    credits.extend(
        generate_refund_transactions(
            refund_transactions
        )
    )

    credits.extend(
        generate_cashback_transactions(
            cashback_count
        )
    )

    credits.extend(
        generate_dispute_reversal_transactions(
            dispute_transactions
        )
    )

    return credits

def generate_successful_transactions():

    debit_count = int(
        NUM_SUCCESSFUL_TRANSACTIONS
        * (1 - CREDIT_PERCENTAGE)
    )

    debit_transactions = [
        generate_debit_transaction()
        for _ in range(debit_count)
    ]

    credit_transactions = (
        generate_credit_transactions(
            debit_transactions
        )
    )

    all_transactions = (
        debit_transactions
        + credit_transactions
    )

    all_transactions.sort(
        key=lambda x: (
            x["Date"],
            x["Posting Date"]
        )
    )

    csv_transactions = []

    for txn in all_transactions:

        csv_transactions.append(
            {
                "Date":
                    txn["Date"],

                "Transaction Description":
                    txn["Transaction Description"],

                "Merchant Category":
                    txn["Merchant Category"],

                "Amount":
                    txn["Amount"],

                "Type":
                    txn["Type"],

                "Posting Date":
                    txn["Posting Date"]
            }
        )

    df = pd.DataFrame(
        csv_transactions
    )

    df.to_csv(
        DATA_DIR /
        "successful_transactions.csv",
        index=False
    )

    print(
        f"Generated {len(df)} successful transactions"
    )

    return df


def generate_authentication_declines():

    rows = []

    for _ in range(NUM_AUTH_DECLINES):

        category = choose_category()

        merchant_name = weighted_choice(
            MERCHANT_WEIGHTS[category]
        )

        reason = random.choices(
            AUTH_DECLINE_REASONS,
            weights=[
                r["weight"]
                for r in AUTH_DECLINE_REASONS
            ],
            k=1
        )[0]

        mapping = next(
            (
                code
                for code in DECLINE_CODES
                if code["decline_code"]
                == reason["decline_code"]
            ),
            None
        )

        rows.append(
            {
                "Date":
                    get_random_transaction_date(),

                "Amount":
                    get_random_amount(
                        category,
                        merchant_name
                    ),

                "Merchant":
                    merchant_name,

                "Decline Reason":
                    reason["decline_reason"],

                "ACS Status":
                    reason["acs_status"],

                "Decline Code":
                    reason["decline_code"],

                "Category":
                    mapping["category"],

                "Recommendation":
                    mapping["recommendation"]
            }
        )

    df = pd.DataFrame(rows)

    df.to_csv(
        DATA_DIR /
        "authentication_declines.csv",
        index=False
    )

    print(
        f"Generated {len(df)} authentication declines"
    )

    return df


def generate_authorization_declines():

    rows = []

    for _ in range(NUM_AUTHZ_DECLINES):

        category = choose_category()

        merchant_name = weighted_choice(
            MERCHANT_WEIGHTS[category]
        )

        decline = random.choices(
            AUTHORIZATION_DECLINE_REASONS,
            weights=[
                r["weight"]
                for r in AUTHORIZATION_DECLINE_REASONS
            ],
            k=1
        )[0]

        mapping = next(
            (
                code
                for code in DECLINE_CODES
                if code["decline_code"]
                == decline["decline_code"]
            ),
            None
        )

        rows.append(
            {
                "Date":
                    get_random_transaction_date(),

                "Amount":
                    get_random_amount(
                        category,
                        merchant_name
                    ),

                "Merchant":
                    merchant_name,

                "Decline Reason":
                    mapping["category"],

                "ACS":
                    None,

                "Decline Code":
                    mapping["decline_code"],

                "Category":
                    mapping["category"],

                "Recommendation":
                    mapping["recommendation"]
            }
        )

    df = pd.DataFrame(rows)

    df.to_csv(
        DATA_DIR /
        "authorization_declines.csv",
        index=False
    )

    print(
        f"Generated {len(df)} authorization declines"
    )

    return df

if __name__ == "__main__":

    generate_reference_data()

    generate_successful_transactions()

    generate_authentication_declines()

    generate_authorization_declines()