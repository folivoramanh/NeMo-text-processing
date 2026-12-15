# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Independent golden cases for class policy and terminal customer rules."""

PROFILES = {
    "all": {},
    "ordinal-off": {"classes": {"ordinal": "preserve"}},
    "date-time-only": {"default_action": "preserve", "classes": {"date": "normalize", "time": "normalize"}},
    "time-only": {"default_action": "preserve", "classes": {"time": "normalize"}},
    "customer-override": {"rules": [{"input": "St.", "output": "Street"}]},
    "customer": {
        "rules": [
            {"input": "red fox", "output": "product alpha"},
            {"input": "red fox pro", "output": "product beta"},
            {"input": "Model 21st", "action": "preserve"},
            {"input": "111st", "action": "preserve"},
            {"input": "the product", "output": "Model 21st"},
            {"type": "digits", "prefix": "Case #", "output_prefix": "case number "},
        ]
    },
}

_ROWS = [
    ("all", "20-30 minutes", "twenty-thirty minutes"),
    ("all", "1!hello", "one!hello"),
    ("ordinal-off", "1st", "1st"),
    ("ordinal-off", "21st", "21st"),
    ("ordinal-off", "111th", "111th"),
    ("ordinal-off", "111st", "one one one st"),
    ("ordinal-off", "The 21st meeting.", "The 21st meeting."),
    ("ordinal-off", "May 21st 2024.", "may twenty first twenty twenty four."),
    (
        "ordinal-off",
        "The 21st meeting is on May 21st 2024 at 12:30.",
        "The 21st meeting is on may twenty first twenty twenty four at twelve thirty.",
    ),
    ("ordinal-off", "We have 42 people.", "We have forty two people."),
    ("date-time-only", "21st", "21st"),
    ("date-time-only", "We have 42 people.", "We have 42 people."),
    ("date-time-only", "May 5 2024.", "may fifth twenty twenty four."),
    ("date-time-only", "At 12:30.", "At twelve thirty."),
    ("date-time-only", "Dr. Smith is ready.", "Dr. Smith is ready."),
    ("date-time-only", "I paid $5 million today.", "I paid $5 million today."),
    ("time-only", "May 5 at 12:30.", "May 5 at twelve thirty."),
    ("time-only", "We have 42 at 12:30.", "We have 42 at twelve thirty."),
    ("customer", "red fox", "product alpha"),
    ("customer", "red fox pro", "product beta"),
    ("customer", "red fox is ready.", "product alpha is ready."),
    ("customer", "red fox pro and red fox.", "product beta and product alpha."),
    ("customer", "red fox with Dr. Smith.", "product alpha with doctor Smith."),
    ("customer", "Use Model 21st on May 5.", "Use Model 21st on may fifth."),
    ("customer", "the product is ready.", "Model 21st is ready."),
    ("customer", "111st", "111st"),
    ("customer", "Case #007 is ready.", "case number zero zero seven is ready."),
    ("customer", "Case #123 is on May 5.", "case number one two three is on may fifth."),
    ("customer-override", "St. Louis is ready.", "Street Louis is ready."),
]
CASES = [
    {
        "id": f"custom:{i}",
        "group": "customization",
        "profile": profile,
        "text": text,
        "expected": expected,
        "punct_post_process": True,
    }
    for i, (profile, text, expected) in enumerate(_ROWS)
]
