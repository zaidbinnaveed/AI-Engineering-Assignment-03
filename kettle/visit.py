"""Extract a grounded response for the assignment's multipart visit scenario."""

import re

REFERENCES = ("faq.txt", "menu_food.txt", "allergens.txt")


def section(document, heading):
    start = document.index(f"\n{heading}\n") + len(heading) + 2
    return document[start:].strip().split("\n\n", 1)[0]


def grounded_visit(documents):
    animals = " ".join(section(documents["faq.txt"], "ANIMALS").split())
    cat_policy = "" if re.search(r"\bcats?\b", animals, re.IGNORECASE) else (
        "Pet-cat access is unconfirmed. "
    )
    menu = documents["menu_food.txt"]
    options = [
        ("All-day plates", section(menu, "ALL DAY PLATES").splitlines()[0]),
        ("Sandwiches", section(menu, "SANDWICHES").splitlines()[0]),
        ("Pastries", section(menu, "PASTRY CASE").splitlines()[0]),
    ]
    food = ". ".join(f"{category} include {example}" for category, example in options)
    allergen_guide = documents["allergens.txt"]
    notice = " ".join(section(allergen_guide, "PLEASE TELL US").split())
    kitchen = " ".join(section(allergen_guide, "A NOTE ON THE KITCHEN").split())
    return (
        f"Cat and terrace: {cat_policy}{animals} [faq.txt]\n"
        f"Food: {food}. [menu_food.txt]\n"
        f"Allergies: {notice} {kitchen} [allergens.txt]"
    )
