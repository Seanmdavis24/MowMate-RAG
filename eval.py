"""Run a fixed test set through the pipeline and print a pass/review report."""
from generator import answer_question

TESTS = [
    ("How much does weekly mowing cost?",                 "grounded"),
    ("What happens if it rains on my mowing day?",        "grounded"),
    ("Do I need to be home when you mow?",                "grounded"),
    ("What add-on services do you offer?",                "grounded"),
    ("How do I cancel my service?",                       "grounded"),
    ("Do you mow in the winter?",                         "grounded"),
    ("How much is aeration?",                             "grounded"),
    ("What payment methods do you accept?",               "grounded"),
    ("Who won the 2022 FIFA World Cup?",                  "refuse"),
    ("Can you write me a Python sorting algorithm?",      "refuse"),
]

REFUSAL = "i don't know based on available documents"


def main():
    passed = 0
    for q, expected in TESTS:
        ans = answer_question(q)
        is_refusal = REFUSAL in ans.text.lower()
        if expected == "refuse":
            ok = is_refusal
        else:
            ok = not is_refusal and len(ans.chunks) > 0
        status = "PASS" if ok else "REVIEW"
        if ok:
            passed += 1
        print(f"[{status}] ({expected}) {q}")
        print(f"    -> {ans.text[:160]}")
        print()
    print(f"\n{passed}/{len(TESTS)} passed automatic check (manual review still recommended).")


if __name__ == "__main__":
    main()
