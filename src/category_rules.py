CATEGORY_RULES = {

    "Product Quality": {

        # Strong phrases
        "poor quality": 5,
        "high quality": 5,
        "good quality": 5,
        "bad taste": 5,
        "great taste": 5,
        "tastes horrible": 5,
        "expired product": 5,
        "stale food": 5,
        "defective product": 5,
        "not fresh": 5,
        "product quality": 5,
        "spoiled food": 5,

        # Category-specific words
        "quality": 2,
        "taste": 2,
        "tastes": 2,
        "flavor": 2,
        "flavour": 2,
        "freshness": 2,
        "ingredients": 2,
        "texture": 2,
        "stale": 2,
        "spoiled": 2,
        "expired": 2,
        "defective": 2,
        "rotten": 2,
        "delicious": 2,
        "fresh": 2
    },

    "Delivery & Logistics": {

        "late delivery": 5,
        "arrived late": 5,
        "delivery delay": 5,
        "slow delivery": 5,
        "fast delivery": 5,
        "damaged package": 5,
        "damaged packaging": 5,
        "missing order": 5,
        "never arrived": 5,
        "wrong item": 5,
        "wrong product": 5,
        "on time": 4,
        "delivery time": 4,
        "shipping delay": 5,
        "late shipment": 5,
        "poor packaging": 4,

        "delivery": 2,
        "shipping": 2,
        "shipment": 2,
        "courier": 2,
        "tracking": 2,
        "packaging": 2,
        "delivered": 2
    },

    "Pricing": {

        "too expensive": 5,
        "value for money": 5,
        "waste of money": 4,
        "not worth the price": 5,
        "overpriced product": 5,
        "reasonable price": 5,
        "high price": 5,
        "low price": 5,
        "great deal": 4,
        "worth the money": 5,
        "price increase": 5,

        "expensive": 2,
        "affordable": 2,
        "overpriced": 2,
        "price": 2,
        "prices": 2,
        "cost": 2,
        "discount": 2,
        "pricing": 2,
        "cheaper": 2
    },

    "Customer Service": {

        "customer service": 5,
        "customer support": 5,
        "support team": 5,
        "rude staff": 5,
        "helpful staff": 5,
        "no response": 4,
        "never responded": 5,
        "poor service": 5,
        "excellent service": 5,
        "unresponsive support": 5,
        "support agent": 5,
        "resolved my issue": 4,

        "helpline": 2,
        "unresponsive": 2,
        "representative": 2
    },

    "Returns & Refunds": {

        "return request": 5,
        "refund request": 5,
        "refund denied": 5,
        "refund rejected": 5,
        "received my refund": 5,
        "money back": 5,
        "return policy": 5,
        "refund policy": 5,
        "refund process": 5,
        "replacement product": 5,
        "return the product": 5,
        "return this product": 5,
        "refund not received": 5,
        "full refund": 5,

        "refund": 3,
        "refunded": 3,
        "refunds": 3,
        "replacement": 2,
        "returned": 2
    }
}


CATEGORY_ORDER = [
    "Product Quality",
    "Delivery & Logistics",
    "Pricing",
    "Customer Service",
    "Returns & Refunds",
    "Other"
]


# Used only when two categories have equal scores.
CATEGORY_PRIORITY = [
    "Returns & Refunds",
    "Customer Service",
    "Delivery & Logistics",
    "Pricing",
    "Product Quality"
]


DEFAULT_THRESHOLD = 2