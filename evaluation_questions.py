"""Verified evaluation prompts for the cafe knowledge assistant."""
from dataclasses import dataclass


@dataclass(frozen=True)
class EvaluationQuestion:
    question: str
    expected_answer: str
    sources: tuple[str, ...]
    evidence: str = ""


RAG_QUESTIONS = (
    EvaluationQuestion(
        "What are the cafe's Sunday opening hours?",
        "The cafe is open on Sunday from 9:00 AM to 4:00 PM.",
        ("hours.txt",),
        "Sunday 9:00 AM to 4:00 PM",
    ),
    EvaluationQuestion(
        "How much does a Kettle Brew cost when ordered for two people?",
        "A Kettle Brew for two costs $9.00.",
        ("prices.txt",),
        "$9.00 for a kettle for two",
    ),
    EvaluationQuestion(
        "Which sweet item is explicitly marked vegan?",
        "The Vegan Oat Cookie is listed as vegan.",
        ("menu.txt",),
        "Vegan Oat Cookie",
    ),
    EvaluationQuestion(
        "What can a child choose from the kids menu?",
        "The choices are a Mini Cheese Toastie, Fruit Cup, and Babyccino.",
        ("menu.txt",),
        "Mini Cheese Toastie, Fruit Cup and Babyccino",
    ),
    EvaluationQuestion(
        "Can a wheelchair user reach the patio, and how many patio tables are accessible?",
        "The patio is reached by a gentle ramp; two of its six tables are wheelchair accessible.",
        ("accessibility.txt",),
        "two of which are wheelchair accessible",
    ),
    EvaluationQuestion(
        "What steps should staff take before confirming an allergy-sensitive order?",
        "Staff check the allergen binder, wash their hands, change gloves, and use clean utensils.",
        ("staff_policies.txt",),
        "check the allergen binder",
    ),
    EvaluationQuestion(
        "Can the kitchen guarantee that a menu item is free from cross-contact?",
        "No. Major allergens share a kitchen, cross-contact is possible, and no item is guaranteed allergen-free.",
        ("allergies.txt",),
        "cross-contact is possible",
    ),
    EvaluationQuestion(
        "Where does a guest find the Wi-Fi password?",
        "The Wi-Fi password is printed on the receipt.",
        ("faqs.txt",),
        "password is printed on your receipt",
    ),
    EvaluationQuestion(
        "For what group size can someone book, and how far ahead?",
        "Parties of six or more may reserve by phone up to 14 days ahead; the patio cannot be reserved.",
        ("faqs.txt",),
        "parties of six or more",
    ),
    EvaluationQuestion(
        "Which plant milks are offered, and what is the surcharge?",
        "Oat, soy, and almond milk are available for an additional $0.60.",
        ("prices.txt",),
        "adds $0.60",
    ),
    EvaluationQuestion(
        "How does the loyalty card work, and which payment methods are accepted?",
        "The ninth drink is free after eight paid drinks; cards, mobile pay, and cash are accepted.",
        ("prices.txt",),
        "the ninth drink is free",
    ),
    EvaluationQuestion(
        "When does the patio close for bad weather, and what happens to guests with dogs?",
        "The patio closes in heavy rain or strong wind. Guests with dogs are offered takeaway because dogs cannot go indoors.",
        ("staff_policies.txt",),
        "heavy rain or strong wind",
    ),
)

UNSUPPORTED_QUESTIONS = (
    EvaluationQuestion(
        "Can I book a private dining room for a birthday?",
        "The documents do not state whether a private dining room is available.",
        (),
    ),
    EvaluationQuestion(
        "Does the cafe host live music on Friday evenings?",
        "The documents do not mention live music.",
        (),
    ),
    EvaluationQuestion(
        "Is there a monthly discount for catering orders?",
        "The documents do not mention catering or a catering discount.",
        (),
    ),
)

SEMANTIC_QUERIES = (
    EvaluationQuestion(
        "Can I order a hot tea with citrus and honey?",
        "The Kettle Brew is a spiced black tea with honey and orange peel.",
        ("menu.txt",),
        "Kettle Brew",
    ),
    EvaluationQuestion(
        "Where could I sit outdoors with some shade?",
        "Half of the patio tables are under an awning.",
        ("accessibility.txt",),
        "Half of the patio tables are under an awning",
    ),
    EvaluationQuestion(
        "Is there a gradual route from the entrance to the outdoor seating?",
        "The patio is reached by a gentle ramp.",
        ("accessibility.txt",),
        "gentle ramp",
    ),
)

PART_C_QUESTIONS = (
    EvaluationQuestion(
        "What's the price of a cappuccino?",
        "A cappuccino costs $4.20.",
        ("prices.txt",),
        "Cappuccino $4.20",
    ),
    EvaluationQuestion(
        "Which foods are listed as gluten-free?",
        "Tomato Basil Soup, House Garden Salad, and Flourless Chocolate Cake are listed as gluten-free.",
        ("menu.txt",),
        "Gluten-free: Tomato Basil Soup",
    ),
    EvaluationQuestion(
        "How much would oat milk add to a drink?",
        "Plant milk, including oat milk, adds $0.60.",
        ("prices.txt",),
        "adds $0.60",
    ),
    EvaluationQuestion(
        "Is there a step-free way into the cafe, and does it have an automatic door?",
        "Yes. The entrance is step-free and has an automatic door.",
        ("accessibility.txt",),
        "Step-free entrance",
    ),
    EvaluationQuestion(
        "What should a guest with an allergy tell staff, and what should staff check?",
        "Tell the staff member before ordering; staff check the allergen binder before confirming an item.",
        ("staff_policies.txt",),
        "check the allergen binder",
    ),
    EvaluationQuestion(
        "Can the cafe provide a private room for a meeting?",
        "The documents do not say whether a private room is available.",
        (),
    ),
)

REACT_CHALLENGE = (
    "I'm visiting on Sunday morning with my toddler and a friend who uses a wheelchair. "
    "When does the cafe open, what can my child order, and are any patio tables wheelchair accessible? "
    "Also, can we reserve a private room?"
)
