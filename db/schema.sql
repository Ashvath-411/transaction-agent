-- I'll add AAN later, we'll just use ID for now, ID will be pk for all tables
CREATE TABLE successful_transactions (
    id SERIAL PRIMARY KEY,
    transaction_date DATE NOT NULL,
    transaction_description VARCHAR(255) NOT NULL,
    merchant_category VARCHAR(100) NOT NULL,
    amount DECIMAL(10,2) NOT NULL,
    transaction_type VARCHAR(10) NOT NULL,
    posting_date DATE NOT NULL
);


-- both auth and authz will be used to store declined transactions
CREATE TABLE authentication_declines (
    id SERIAL PRIMARY KEY,
    decline_date DATE NOT NULL,
    amount DECIMAL(10,2) NOT NULL,
    merchant VARCHAR(255) NOT NULL,
    decline_reason VARCHAR(255) NOT NULL,
    acs_status VARCHAR(10) NOT NULL,
    decline_code VARCHAR(20) NOT NULL,
    category VARCHAR(100) NOT NULL,
    recommendation TEXT NOT NULL
);

CREATE TABLE authorization_declines (
    id SERIAL PRIMARY KEY,
    decline_date DATE NOT NULL,
    amount DECIMAL(10,2) NOT NULL,
    merchant VARCHAR(255) NOT NULL,
    decline_reason VARCHAR(255) NOT NULL,
    decline_code VARCHAR(20) NOT NULL,
    category VARCHAR(100) NOT NULL,
    recommendation TEXT NOT NULL
);


CREATE TABLE merchant_details (
    id SERIAL PRIMARY KEY,
    merchant_name VARCHAR(255) NOT NULL,
    merchant_city VARCHAR(100) NOT NULL,
    merchant_category VARCHAR(100) NOT NULL
);

CREATE TABLE decline_code_mapping (
    decline_code VARCHAR(20) PRIMARY KEY,
    category VARCHAR(100) NOT NULL,
    recommendation TEXT NOT NULL
);

CREATE INDEX idx_successful_date
ON successful_transactions(transaction_date);

CREATE INDEX idx_successful_category
ON successful_transactions(merchant_category);

CREATE INDEX idx_auth_decline_date
ON authentication_declines(decline_date);

CREATE INDEX idx_authz_decline_date
ON authorization_declines(decline_date);

CREATE INDEX idx_merchant_name
ON merchant_details(merchant_name);