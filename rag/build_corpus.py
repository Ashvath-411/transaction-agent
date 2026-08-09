"""
Deterministic builder for rag/intent_corpus.json.

Design goals (production-grade intent retrieval corpus):
  * NO placeholder tokens ([DATE], [AMOUNT], ...). They embed literally and
    poison both BM25 (spurious "date"/"amount" tokens) and dense vectors.
    Every filter template is expanded with VARIED, realistic concrete values
    so no single value dominates the token distribution.
  * Intent-pure neighbourhoods. The classifier's confidence comes from only the
    top-5 fused docs, so a phrasing that lives in two intents drops confidence
    below the DIRECT tier. "what is this charge / who made this / explain this"
    => inquire ONLY (curiosity = retrieve details). dispute is reserved for
    explicit distrust / non-recognition / fraud / billing error.
  * Balanced classes (~1.2x spread) so imbalance doesn't bias top-k fill.
  * Punctuation-only duplicates removed (tokenize() strips '?', so "x" and "x?"
    are identical to BM25 and near-identical to dense).
  * A curated, representative typo set (dense generalises typos; we don't need
    the full cartesian product) + broad single-word / merchant / colloquial
    coverage for robustness to "any query".
"""

import itertools
import json
from pathlib import Path

# ----------------------------------------------------------------------------
# Value pools. Rotated deterministically so tokens spread evenly across docs.
# ----------------------------------------------------------------------------
DATES = itertools.cycle([
    "5 june", "12 may", "20 november", "3rd july", "28 february",
    "last month", "last week", "this month", "yesterday", "1st june",
    "last statement", "24th june", "nov 6", "15 august",
])
DATE_RANGES = itertools.cycle([
    "1 june and 30 june", "may and july", "1 and 15 august",
    "june and november", "last week", "1st and 10th may",
])
AMOUNTS = itertools.cycle([
    "500", "1000", "2000", "5000", "250", "10000", "3000", "750", "1500",
])
AMOUNTS2 = itertools.cycle([
    "5000", "10000", "3000", "2000", "8000", "1500", "6000", "4000", "20000",
])
CATEGORIES = itertools.cycle([
    "food", "fuel", "travel", "shopping", "groceries",
    "entertainment", "medical", "utilities",
])
TYPES = itertools.cycle(["debit", "credit", "refund"])
COUNTS = itertools.cycle(["5", "10", "3", "20", "50", "15"])
SORT_FIELDS = itertools.cycle(["amount", "date"])


def fill(template: str) -> str:
    """Expand {date}/{amount}/... placeholders with the next pooled value."""
    return template.format(
        date=next(DATES),
        date2=next(DATES),
        range=next(DATE_RANGES),
        amount=next(AMOUNTS),
        amount2=next(AMOUNTS2),
        category=next(CATEGORIES),
        type=next(TYPES),
        count=next(COUNTS),
        sort=next(SORT_FIELDS),
    )


def expand(templates: list[str]) -> list[str]:
    return [fill(t) for t in templates]


# ============================================================================
# INTENT: inquire  — retrieve successful transaction info (incl. "what is this")
# ============================================================================
inquire = {
    "general": [
        "show my transactions", "show my recent transactions",
        "show my latest transactions", "display my transaction history",
        "list my transactions", "show my account activity",
        "show my successful transactions", "view my transactions",
        "show my payment history", "show my card transactions",
        "can i see my transactions", "fetch my transaction history",
        "i want to see my transaction history", "can you display my past payments",
        "show me all payments made on my card", "i need to review my spending",
        "let me look through my payments", "can i check my card activity",
        "what have i been spending on", "show me my purchases",
    ],
    "date_filter": expand([
        "show my transactions from {date}", "show transactions between {range}",
        "show transactions after {date}", "show transactions before {date}",
        "list payments from {date}", "what did i spend on {date}",
        "fetch transactions from {range}", "show me activity between {range}",
        "retrieve transactions for my previous statement",
        "show transactions for my current billing period",
        "list all payments from my last billing period",
        "pull up transactions made during {range}",
        "what payments did i make after {date}",
        "transactions from {date}", "spending on {date}",
    ]),
    "amount_filter": expand([
        "show transactions above {amount}", "show transactions below {amount}",
        "show transactions between {amount} and {amount2}",
        "show payments greater than {amount}", "show payments less than {amount}",
        "list transactions in the range of {amount} to {amount2}",
        "fetch transactions exceeding {amount}",
        "show me any spend above {amount}",
        "what payments were more than {amount}",
        "show large transactions on my card",
        "show small transactions on my card",
        "transactions over {amount}", "anything above {amount}",
    ]),
    "type_filter": expand([
        "show my {type} transactions", "list all {type} payments",
        "display {type} transaction history", "show only {type} entries",
        "filter transactions by {type}", "retrieve {type} payments",
        "what are my recent {type} transactions",
        "view only {type} entries on my card",
    ]),
    "category_filter": expand([
        "show my {category} transactions", "list all {category} payments",
        "display {category} spending history", "filter transactions by {category}",
        "retrieve all {category} purchases", "show only {category} expenses",
        "can i see my {category} spending", "what have i spent on {category}",
        "show recent {category} purchases", "how much have i spent on {category}",
        "view {category} expenses on my card", "my {category} spends",
    ]),
    "sorting": expand([
        "sort transactions by {sort}", "order my transactions by {sort}",
        "show highest value transactions first", "show newest transactions first",
        "show my biggest transactions", "show my smallest transactions",
    ]),
    "result_limit": expand([
        "show my last {count} transactions",
        "show only the latest {count} transactions",
        "display the latest {count} transactions",
        "limit the results to {count} transactions",
        "give me {count} recent transactions",
        "show {count} most recent payments",
        "pull up {count} latest card payments",
        "retrieve the last {count} entries",
    ]),
    "combined_filters": expand([
        "show transactions from {date} above {amount}",
        "show payments between {range} over {amount}",
        "list transactions from {date} under {amount}",
        "show {category} transactions from {date}",
        "fetch {category} transactions between {range}",
        "what did i spend on {category} during {range}",
        "list {category} expenses from {date} onwards",
        "show {category} payments above {amount}",
        "display {category} expenses under {amount}",
        "show {type} transactions from {date}",
        "show {type} transactions above {amount}",
        "show last {count} transactions sorted by {sort}",
        "show top {count} transactions ordered by {sort}",
        "show {category} transactions above {amount} from {date}",
    ]),
    "natural_language": [
        "where did i spend my money", "how much have i spent recently",
        "what are my latest payments", "can you show my recent spending",
        "did i spend anything today", "have i made any large purchases recently",
        "where did most of my money go", "what did i spend on this month",
        "what payments have i made recently", "have i received any money recently",
        "where is all my money going", "what are my biggest expenses",
        "which category did i spend most in", "what was my largest transaction this month",
        "show me where my money went last month", "how much did i spend at that merchant",
    ],
    "detail_lookup": [
        "can you tell me more about this transaction",
        "could you give me details on this payment", "what is this charge",
        "what purpose does this payment serve", "what did i buy here",
        "how did this charge appear on my account", "can you explain this transaction",
        "i need more details about this payment", "can you tell me more about this entry",
        "what is this transaction", "what is this payment",
        "what was this payment for", "where did this charge come from",
        "who did i pay here", "what merchant is this",
        "can you explain this charge", "give me the details of this transaction",
    ],
    "boundary_queries": [
        "show completed transactions", "show processed payments",
        "list successful card payments", "show transactions that went through",
        "show approved transactions", "show settled transactions",
        "show posted transactions", "show transactions that were not declined",
        "show non-declined transactions", "list all successful purchases",
    ],
    "conversational_noise": [
        "could you pull up my recent spending", "i just want to check my payments",
        "can i have a look at my transactions", "let me see what i've spent",
        "uh can you show me my transactions", "could you just pull up my history",
        "hey can i see what i've spent recently", "i wanna take a look at my recent payments",
        "mind pulling up my card activity",
        "yeah i just wanted to check my transaction history",
        "can you quickly show me my recent activity",
    ],
    "short_queries": [
        "recent transactions", "transaction history", "latest payments",
        "my spending", "account activity", "my transactions", "card activity",
        "my payments", "spending summary",
    ],
    "follow_up": [
        "tell me more", "show more details", "give me more information",
        "expand this transaction", "show additional details",
        "what else can you tell me", "can you elaborate",
        "i want to know more about this", "can you break this down further",
    ],
    "all_transactions": [
        "show all my transactions", "show all transactions",
        "list all my transactions", "get all my transactions",
        "show me all my payments", "show everything", "show all",
        "show all my spending", "pull up all my transactions",
        "show all my amazon transactions", "get all my amazon purchases",
    ],
    "one_word_queries": [
        "transactions", "payments", "spending", "history", "purchases",
        "expenses", "activity",
    ],
    "merchant_queries": [
        "show my amazon transactions", "amazon transactions", "my amazon payments",
        "swiggy orders", "zomato payments", "netflix charges", "uber rides",
        "show flipkart", "what have i spent at amazon",
        "how much have i spent at flipkart", "all my uber transactions",
        "show my rapido rides", "myntra orders", "blinkit orders",
        "phonepe transactions", "dmart purchases", "irctc bookings",
    ],
    "one_word_merchants": [
        "amazon", "flipkart", "swiggy", "zomato", "netflix", "uber", "ola",
        "myntra", "paytm", "phonepe", "bigbasket", "blinkit", "zepto",
        "rapido", "dominos", "dmart",
    ],
    "colloquial": [
        "where did my money go", "what did i buy", "things i bought",
        "stuff i bought", "show me what i spent", "whats on my card",
        "what charges are on my card", "show me my card activity",
        "give me my transaction history", "check my transactions",
        "look up my transactions", "lemme see my spends", "wheres my money going",
    ],
    "ordinal_filter": [
        "show my first amazon transaction", "show the most recent zomato order",
        "show the oldest flipkart charge", "what was my last fuel purchase",
        "show my first transaction ever", "show my latest paytm payment",
        "what is the last thing i bought", "show my most recent transaction",
        "show the earliest transaction on my card", "show the last cashback",
        "show only the first swiggy order",
    ],
    "refund_queries": [
        "show my refunds", "show my amazon refunds", "amazon refunds",
        "any refunds", "refunds", "did i get any refunds",
        "have i received any refunds", "refunds from amazon",
        "flipkart refunds", "swiggy refunds", "any reversals",
        "cashback received", "any cashback", "my refunds this month",
    ],
    "relative_time": [
        "transactions today", "transactions this month", "transactions last month",
        "transactions last week", "amazon charges last month",
        "did i spend anything last week", "how much did i spend on food today",
        "my fuel spending today", "list my shopping purchases",
        "what did i spend on travel", "how much on groceries",
        "spending this week", "what did i spend today",
    ],
    "utility_and_bills": [
        "mobile bill", "my phone bill", "show my mobile bills", "mobile recharge",
        "broadband bill", "telecom transactions", "recharge transactions",
        "my recharges", "utility bills", "show my utility bills", "rent payments",
        "insurance payments", "electricity bill", "internet bill", "gas bill",
        "dth recharge",
    ],
    "fuel_forms": [
        "indian oil transactions", "indianoil transactions",
        "show my indian oil transactions", "any indian oil transactions",
        "io transactions", "io fuel", "io petrol", "my fuel spends",
        "petrol transactions", "hp petrol", "bharat petroleum",
        "show my fuel purchases", "fuel spending this month",
    ],
    "multi_merchant": [
        "show my swiggy and amazon transactions", "swiggy and amazon transactions",
        "show my amazon and flipkart payments", "amazon and flipkart transactions",
        "show my zomato and swiggy orders", "show my uber and ola rides",
        "show my netflix and hotstar payments", "transactions from amazon and flipkart",
        "my amazon and swiggy spends", "show my amazon and swiggy spends last month",
        "amazon and swiggy and zomato transactions",
        "show my flipkart and myntra transactions",
        "list my amazon and flipkart purchases",
        "show my ola and uber and rapido trips",
        "transactions from amazon, flipkart and myntra",
        "show my swiggy and zomato food orders", "amazon and flipkart spends over 1000",
    ],
    "typos": [
        "show my transactons", "show my transactions form last month",
        "my amazon paymnts", "show my flipkart transactons",
        "recent trasactions", "show my swiggy paymnets",
        "how much did i spnd on food", "show my amazon paymnts this month",
        "my recent tranasctions", "what did i spend on grocries",
        "show my recnt transactions", "amazon transactons",
    ],
}

# ============================================================================
# INTENT: decline  — info about declined / failed transactions
# ============================================================================
decline = {
    "general": [
        "show recent declines", "why was my card declined",
        "why was my transaction declined", "show my declined transactions",
        "show all declined payments", "show failed transactions",
        "show payment failures", "why did my payment fail",
        "list declined card transactions", "display failed payments",
        "show declined transaction history", "show transactions that were declined",
        "retrieve declined transactions", "why didn't my transaction go through",
        "show me all my payment rejections", "pull up declined card activity",
        "what transactions were blocked", "list all unsuccessful payment attempts",
        "why did the payment get blocked", "show my rejected payments",
    ],
    "authentication": [
        "show authentication declines", "show authentication failed transactions",
        "show transactions declined during authentication", "list authentication failures",
        "show authentication related declines", "retrieve authentication declined payments",
        "show failed authentication attempts", "why did my transaction fail at authentication",
        "which transactions failed due to authentication",
        "show me declines caused by authentication errors",
        "list payments that couldn't complete authentication",
        "otp failed transactions",
    ],
    "authorization": [
        "show authorization declines", "show authorization failed transactions",
        "show transactions declined during authorization", "list authorization failures",
        "show authorization related declines", "retrieve authorization declined payments",
        "show bank authorization failures", "why did my transaction fail at authorization",
        "which payments were rejected at authorization",
        "show me declines caused by authorization issues",
        "list transactions where authorization was denied",
        "insufficient funds declines",
    ],
    "date_filter": expand([
        "show declined transactions from {date}", "show failed transactions from {date}",
        "show declined transactions between {range}",
        "show declined transactions after {date}",
        "show authentication declines from {date}",
        "show authorization declines from {date}",
        "show failed transactions from my previous statement",
        "which payments were declined during {range}",
        "fetch failed payments from {date} onwards",
        "declined transactions {date}",
    ]),
    "amount_filter": expand([
        "show declined transactions above {amount}",
        "show failed payments below {amount}",
        "show declined transactions between {amount} and {amount2}",
        "list rejected payments over {amount}", "show high value declines",
        "show authorization failures above {amount}",
        "which large payments were declined", "fetch failed payments under {amount}",
    ]),
    "combined_filters": expand([
        "show declined transactions from {date} above {amount}",
        "show failed payments between {range} over {amount}",
        "show declined {category} transactions from {date}",
        "list failed {category} payments between {range}",
        "show declined {category} transactions above {amount}",
        "show declined {type} transactions",
        "show declined {type} transactions from {date}",
        "show authentication declines from {date} above {amount}",
        "show last {count} declined transactions sorted by {sort}",
        "list failed transactions ordered by {sort}",
    ]),
    "natural_language": [
        "my payment got declined", "my payment didn't go through",
        "my card was declined", "why couldn't i complete the payment",
        "my payment was unsuccessful", "the transaction failed",
        "the payment got rejected", "can you tell me why my payment failed",
        "why was my card rejected", "i couldn't make the payment",
        "why was my transaction rejected", "why did the bank reject my payment",
        "the bank declined my payment", "i keep getting declined at checkout",
        "my card isn't going through anywhere", "something went wrong with my payment",
    ],
    "terse_colloquial": [
        "card not working", "my card not working", "card wont work",
        "card isnt working", "card keeps declining", "my card keeps declining",
        "keeps declining", "it keeps declining", "cant pay", "i cant pay",
        "cant make payment", "cant checkout", "payment not working",
        "payment keeps failing", "keeps failing", "wont let me pay",
        "not letting me pay", "card getting rejected",
    ],
    "short_queries": [
        "declined transactions", "failed payments", "card declined",
        "payment failures", "authorization failure", "declines",
        "failed transactions", "declined payments",
    ],
    "merchant_decline_forms": [
        "show my swiggy declines", "swiggy declines", "my swiggy declines",
        "show my amazon declines", "amazon declines", "show my flipkart declines",
        "flipkart declines", "zomato declines", "show my declined swiggy transactions",
        "show my declined amazon transactions", "my failed swiggy payments",
        "failed amazon payments", "show my failed flipkart payments",
        "swiggy failed transactions", "amazon failed transactions",
        "declined transactions from swiggy", "which swiggy payments were declined",
        "my declined uber rides", "netflix declines", "show my indianoil declines",
        "io declines", "myntra declines",
    ],
    "relative_time": [
        "card declined today", "card declined last week", "card declined this month",
        "show declined transactions today", "show declined transactions last month",
        "failed payments this week", "why did my amazon charge fail",
        "why did my swiggy charge fail", "amazon payment failed",
        "flipkart payment failed", "swiggy payment failed",
        "my payment to amazon didnt go through", "why was my food payment rejected",
        "why was my fuel payment rejected",
    ],
    "typos": [
        "my paymnt was declined", "why was my amazon paymnt declined",
        "declined transactons this month", "my transacton was rejected",
        "why do my paymnts keep failing", "failed paymnts under 500",
        "my card got declined", "why was my payement declined",
        "declined amazon paymnts", "the transacton didnt complete",
        "card declind", "paymnt failed at checkout",
    ],
}

# ============================================================================
# INTENT: dispute  — explicit distrust / non-recognition / fraud / billing error
# ============================================================================
dispute = {
    "general": [
        "i want to dispute a transaction", "raise a dispute",
        "report a transaction", "help me dispute a payment",
        "i need to dispute this transaction", "i want to raise a charge dispute",
        "how do i dispute a transaction", "start a dispute for this payment",
        "i need help with a disputed transaction", "raise a chargeback request",
        "i would like to contest a charge", "i want to challenge this transaction",
        "file a complaint about a transaction", "how do i raise a chargeback",
        "i need to open a dispute case", "dispute this charge",
        "open a dispute", "i'd like to dispute this transaction",
    ],
    "unknown_transaction": [
        "i don't recognize this transaction", "this transaction is not mine",
        "i did not make this payment", "someone else made this transaction",
        "i don't remember making this purchase", "this charge looks unfamiliar",
        "i never made this transaction", "i don't know this merchant",
        "this payment wasn't made by me", "i have no record of making this purchase",
        "this charge doesn't match anything i did",
        "i can't identify this payment on my statement",
        "there's a charge here i don't recognize", "i dont recognise this charge",
        "this is not me", "i dont recognize this",
    ],
    "fraud": [
        "someone used my card without my permission",
        "my card has been used fraudulently", "this looks like fraud",
        "report a fraudulent transaction", "i think my card has been compromised",
        "there is an unauthorized transaction on my account",
        "report unauthorized card usage", "my account has an unauthorized payment",
        "i suspect card fraud", "this payment is fraudulent",
        "my card details were stolen", "i believe my account has been hacked",
        "a transaction was made without my knowledge",
        "this transaction was not authorized by me", "i think my card was skimmed",
        "fraudulent activity on my credit card", "i didn't authorize this charge",
    ],
    "billing_issues": expand([
        "i was charged twice", "this payment was duplicated",
        "i was billed two times for the same purchase", "the merchant charged me twice",
        "the amount charged is incorrect", "i was charged more than expected",
        "the payment amount is wrong", "the merchant overcharged me",
        "this transaction has the wrong amount",
        "i was charged {amount} but it should have been {amount2}",
        "the bill shows {amount} but i only authorized {amount2}",
        "i see two identical charges from the same merchant",
        "the merchant charged more than the agreed price",
        "this charge is higher than what i was shown at checkout",
        "i only ordered once but was billed twice",
        "the refund wasn't applied to my account",
        "i returned the item but was still charged",
    ]),
    "natural_language": [
        "this wasn't me", "something is wrong with this transaction",
        "i think there's a problem with this payment", "this payment looks suspicious",
        "i need help reporting this payment", "i want to complain about this transaction",
        "i don't trust this transaction", "i want to report this payment",
        "i never spent this money", "i think this payment is unauthorized",
        "this charge shouldn't be here", "i don't recall authorizing this",
        "i want this charge investigated", "something is off about this charge",
        "this charge wasn't me",
    ],
    "combined_filters": expand([
        "i want to dispute a payment from {date}",
        "report an unauthorized transaction from {date}",
        "dispute a charge of {amount}", "i don't recognize a payment of {amount}",
        "raise a dispute for a transaction made on {date}",
        "report a fraudulent charge of {amount} on {date}",
        "i was double charged {amount} by the same merchant",
        "dispute a {category} transaction from {date}",
        "i don't recognize a {amount} charge from {date}",
        "dispute the most recent transaction",
        "report my latest transaction as unauthorized",
    ]),
    "conversational_noise": [
        "uh i don't recognize this charge", "hey this transaction doesn't look right",
        "could you help me report this charge", "i wanna report this transaction",
        "need to dispute something on my card", "mind helping me file a dispute",
        "actually i want to contest this charge",
        "i just realized there's a wrong charge on my card",
        "can you help me figure out if i should dispute this",
        "yeah so there's a payment here that doesn't look right",
    ],
    "short_queries": [
        "dispute transaction", "raise dispute", "unauthorized charge",
        "not my transaction", "report fraud", "dispute", "chargeback",
        "fraud on my card",
    ],
    "terse_negation": [
        "wasnt me", "it wasnt me", "that wasnt me", "this wasnt me", "not me",
        "dont know this merchant", "dont know this charge", "dont recognise this",
        "dont recognize this", "i dont recognise it", "i dont recognise this transaction",
        "never seen this charge", "no idea what this is", "no clue what this charge is",
        "not mine", "i didnt do this",
    ],
    "ordinal_reference": [
        "i don't recognize the first transaction",
        "i don't recognize the second transaction",
        "i don't recognize the 3rd one", "i don't recognize the last transaction",
        "i don't recognize the 2nd one", "i don't recognize the fourth transaction",
        "dispute the first one", "dispute the second transaction",
        "i want to dispute the 3rd charge", "the first one isn't mine",
        "the second one doesn't look right", "the third transaction is not mine",
        "the last charge is unauthorized", "i did not make the 2nd payment",
        "that second payment doesn't look right", "the 2nd one wasn't me",
        "i don't recognize the last credit", "i don't recognize the last debit",
        "i don't recognize the last refund", "dispute the last credit",
        "the last credit wasn't me",
    ],
    "date_reference": [
        "i don't recognize the transaction on 31st may",
        "i don't recognize the charge from 15th june",
        "dispute the transaction on nov 6th", "the charge on 31 may doesn't look right",
        "i want to dispute the payment from 6th november",
        "the transaction on 12 jun is not mine",
        "i don't recognize the payment on june 14",
        "i don't recognize the charge on 24th june",
        "this transaction on 31st may was not me",
    ],
    "merchant_reference": [
        "dispute the amazon charge", "dispute the flipkart charge",
        "dispute the swiggy charge", "i don't recognize the amazon charge",
        "i don't recognize the flipkart charge", "the amazon transaction isn't mine",
        "the swiggy transaction isn't mine", "the flipkart charge is fraudulent",
        "someone used my card at amazon", "someone used my card at flipkart",
        "i never authorized the amazon payment", "report the amazon charge as fraud",
        "the amazon charge last month wasn't me", "i didn't make the amazon payment",
    ],
    "typos": [
        "i dont recognonize the amazon charge", "i dont recognise this paymnt",
        "i suspect this transacton is fraudulent", "raise a chargeback for this transacton",
        "please investigate this charge i dont reconise",
        "the swiggy transacton isnt mine", "i didnt authorise this paymnt",
        "this is an unrecognised charge", "the amazon transacton isnt mine",
        "someone made an unauthorised paymnt", "i dont recognize this transacton",
    ],
}

# ============================================================================
# INTENT: out_of_scope  — anything this agent can't do
# ============================================================================
out_of_scope = {
    "unsupported_hdfc": [
        "increase my credit limit", "reduce my credit limit", "block my card",
        "unblock my card", "replace my credit card", "apply for a new credit card",
        "activate my card", "reset my card pin", "change my registered mobile number",
        "update my email address", "apply for a loan", "open a savings account",
        "open a fixed deposit", "close my credit card", "check my reward points",
        "redeem reward points", "convert my purchase to emi",
        "increase my cash withdrawal limit", "request a cheque book",
        "update my kyc details", "cancel my card", "freeze my card",
        "change my billing address", "update my pan", "check card application status",
        "enable international transactions", "disable international transactions",
        "request a duplicate statement", "check my outstanding balance",
        "check my minimum amount due", "pay my credit card bill",
        "set up autopay for my card", "what is my available credit limit",
        "pay my bill", "pay my bill online", "make a payment towards my card",
        "settle my outstanding", "how do i pay my dues", "upgrade my card",
        "get a new pin", "stop my card", "lost my card",
    ],
    "card_action_typos": [
        "blok my card", "block my crad", "unblok my card", "reset my pn",
        "incrase my credit limit", "increse my limit", "cancle my card",
        "activat my card", "aply for a loan", "reedem reward points",
        "freez my card", "clsoe my credit card",
    ],
    "general_chat": [
        "what's the weather today", "tell me a joke",
        "who is the prime minister of india", "what is the capital of france",
        "how do i cook pasta", "recommend a movie", "who won yesterday's cricket match",
        "give me today's news", "find me a hotel", "book me a flight",
        "what time is it in london", "tell me something interesting",
        "what is machine learning", "how are you", "good morning",
        "sing me a song", "what's your name", "thank you", "thanks",
        "who are you", "what can you do", "help", "hello",
    ],
    "other_ai_tasks": [
        "write a python program", "solve this math problem", "translate this sentence",
        "help me write an email", "summarize this document",
        "explain quantum computing to me", "write a cover letter for me",
        "generate a business plan", "help me debug my code",
        "write a product description", "create a spreadsheet formula",
        "convert this data to json", "write a sql query for me",
        "what is 2 plus 2", "write me a poem",
    ],
    "short_queries": [
        "block card", "credit limit", "reward points", "loan", "emi",
        "reset pin", "close account",
    ],
    "acknowledgement": [
        "i authorized the amazon payment", "i do recognize this charge",
        "i recognize the amazon charge", "i remember the amazon charge",
        "that charge is fine", "that was me", "yes i made the amazon payment",
        "yes that charge is mine", "the amazon transaction is mine",
        "that food charge is mine", "yes that was me", "i made this payment",
    ],
}


def main() -> None:
    corpus = [
        {"intent": "inquire",
         "description": "Customer wants to retrieve successful transaction information, including details about a specific charge.",
         "examples": inquire},
        {"intent": "decline",
         "description": "Customer wants information about declined or failed transactions.",
         "examples": decline},
        {"intent": "dispute",
         "description": "Customer distrusts, does not recognize, or reports a successful transaction as fraudulent or incorrectly billed.",
         "examples": dispute},
        {"intent": "out_of_scope",
         "description": "Customer request is outside the supported capabilities of this agent.",
         "examples": out_of_scope},
    ]

    # ---- validation: no cross-intent duplicate strings, no placeholders ----
    seen: dict[str, str] = {}
    counts: dict[str, int] = {}
    for entry in corpus:
        n = 0
        for cat, exs in entry["examples"].items():
            for e in exs:
                n += 1
                assert "[" not in e and "]" not in e, f"placeholder leaked: {e!r}"
                assert "{" not in e, f"unfilled template: {e!r}"
                key = e.lower().strip()
                if key in seen and seen[key] != entry["intent"]:
                    raise SystemExit(
                        f"CROSS-INTENT COLLISION: {e!r} in "
                        f"{seen[key]} and {entry['intent']}"
                    )
                seen[key] = entry["intent"]
        counts[entry["intent"]] = n

    path = Path("rag/intent_corpus.json")
    path.write_text(json.dumps(corpus, indent=2, ensure_ascii=False) + "\n")
    print("counts:", counts, "total:", sum(counts.values()))
    print("unique strings:", len(seen))


if __name__ == "__main__":
    main()
