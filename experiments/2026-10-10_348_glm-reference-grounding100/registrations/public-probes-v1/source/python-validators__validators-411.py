import json, validators
addresses = ["stephen @example.com", "step;hen@example.com", "é;hen@example.com", "\u00a0@example.com", "valid@example.com"]
print(json.dumps({value: bool(validators.email(value)) for value in addresses}, ensure_ascii=False))
