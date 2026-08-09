from datetime import date, datetime
from decimal import Decimal


def make_json_safe(record: dict) -> dict:

    output = {}

    for key, value in record.items():

        if isinstance(value, (date, datetime)):
            output[key] = value.isoformat()

        elif isinstance(value, Decimal):
            output[key] = float(value)

        else:
            output[key] = value

    return output