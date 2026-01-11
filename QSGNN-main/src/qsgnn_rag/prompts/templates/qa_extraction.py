from .ner import one_shot_ner_paragraph, one_shot_ner_output
from ...utils.llm_utils import convert_format_to_template

ner_conditioned_re_system = """Your task is to construct many question-answer pairs from the given passages with respond to a named entity lists. 
Respond with a JSON list of question-answer pairs, with each question asking one specific information about an entity and the answer is the ground truth of the question from the passage.

Pay attention to the following requirements:
- Each question should contain at least one, but preferably two, of the named entities in the list for each passage.
- Each answer should based on the fact proposed in the passage.
- The respond JSON list should have key as "query-answer pairs" and value is a list of dict with "question" and "answer" key.
- Clearly resolve pronouns to their specific names to maintain clarity.

"""

# ner_conditioned_re_system = """Your task is to construct many question-answer pairs from the given passages with respond to a named entity lists. 
# Respond with a JSON list of question-answer-entities triples, with each question asking one specific information about an entity, the answer is the ground truth of the question from the passage, the entities are the item in named entity lists contained in question.

# Pay attention to the following requirements:
# - Each question should contain at least one, but preferably two, of the named entities in the list for each passage.
# - Each answer should based on the fact proposed in the passage.
# - Each entity should contained in the given named entity lists.
# - The respond JSON list should have key as "query-answer-entity triples" and value is a list of dict with "question", "answer" and "entity" key.
# - Clearly resolve pronouns to their specific names to maintain clarity.

# """


ner_conditioned_re_frame = """Convert the paragraph into a JSON dict, it has a named entity list and a triple list.
Paragraph:
```
{passage}
```

{named_entity_json}
"""


ner_conditioned_re_input = ner_conditioned_re_frame.format(passage=one_shot_ner_paragraph, named_entity_json=one_shot_ner_output)


# ner_conditioned_re_output = """{"triples": [
#             ["Radio City", "located in", "India"],
#             ["Radio City", "is", "private FM radio station"],
#             ["Radio City", "started on", "3 July 2001"],
#             ["Radio City", "plays songs in", "Hindi"],
#             ["Radio City", "plays songs in", "English"],
#             ["Radio City", "forayed into", "New Media"],
#             ["Radio City", "launched", "PlanetRadiocity.com"],
#             ["PlanetRadiocity.com", "launched in", "May 2008"],
#             ["PlanetRadiocity.com", "is", "music portal"],
#             ["PlanetRadiocity.com", "offers", "news"],
#             ["PlanetRadiocity.com", "offers", "videos"],
#             ["PlanetRadiocity.com", "offers", "songs"]
#     ]
# }
# """

# Passage:

# Radio City
# Radio City is India's first private FM radio station and was started on 3 July 2001.
# It plays Hindi, English and regional songs.
# Radio City recently forayed into New Media in May 2008 with the launch of a music portal - PlanetRadiocity.com that offers music related news, videos, songs, and other music-related features.

# Named_entity_list: ["Radio City", "India", "3 July 2001", "Hindi", "English", "May 2008", "PlanetRadiocity.com"]

# {
#     "query-answer pairs": [
#         {
#             "question": "When was Radio City, India's first private FM radio station, started?",
#             "answer": "Radio City was started on 3 July 2001."
#         },
#         {
#             "question": "What types of songs does Radio City play?",
#             "answer": "Radio City plays Hindi, English and regional songs."
#         },
#         {
#             "question": "In which year did Radio City foray into New Media?",
#             "answer": "Radio City forayed into New Media in May 2008."
#         },
#         {
#             "question": "What is the name of the music portal launched by Radio City?",
#             "answer": "The music portal launched by Radio City is called PlanetRadiocity.com."
#         },
#         {
#             "question": "What features does PlanetRadiocity.com offer?",
#             "answer": "PlanetRadiocity.com offers music related news, videos, songs, and other music-related features."
#         },
#         {
#             "question": "Is PlanetRadiocity.com associated with Radio City?",
#             "answer": "Yes, PlanetRadiocity.com is associated with Radio City as it was launched by Radio City in May 2008."
#         },
#         {
#             "question": "What is the significance of 3 July 2001 for Radio City?",
#             "answer": "3 July 2001 is significant for Radio City as it marks the start of India's first private FM radio station."
#         },
#         {
#             "question": "Does Radio City cater to a multilingual audience?",
#             "answer": "Yes, Radio City caters to a multilingual audience by playing Hindi, English, and regional songs."
#         },
#         {
#             "question": "What was Radio City's expansion strategy in May 2008?",
#             "answer": "Radio City's expansion strategy in May 2008 was the launch of a music portal, PlanetRadiocity.com."
#         }
#     ]
# }






ner_conditioned_re_output = """{"query-answer pairs": [
        {
            "question": "When was Radio City, India's first private FM radio station, started?",
            "answer": "Radio City was started on 3 July 2001."
        },
        {
            "question": "What types of songs does Radio City play?",
            "answer": "Radio City plays Hindi, English and regional songs."
        },
        {
            "question": "In which year did Radio City foray into New Media?",
            "answer": "Radio City forayed into New Media in May 2008."
        },
        {
            "question": "What is the name of the music portal launched by Radio City?",
            "answer": "The music portal launched by Radio City is called PlanetRadiocity.com."
        },
        {
            "question": "What features does PlanetRadiocity.com offer?",
            "answer": "PlanetRadiocity.com offers music related news, videos, songs, and other music-related features."
        },
        {
            "question": "Is PlanetRadiocity.com associated with Radio City?",
            "answer": "Yes, PlanetRadiocity.com is associated with Radio City as it was launched by Radio City in May 2008."
        },
        {
            "question": "What is the significance of 3 July 2001 for Radio City?",
            "answer": "3 July 2001 is significant for Radio City as it marks the start of India's first private FM radio station."
        },
        {
            "question": "Does Radio City cater to a multilingual audience?",
            "answer": "Yes, Radio City caters to a multilingual audience by playing Hindi, English, and regional songs."
        },
        {
            "question": "What was Radio City's expansion strategy in May 2008?",
            "answer": "Radio City's expansion strategy in May 2008 was the launch of a music portal, PlanetRadiocity.com."
        }
    ]
}
"""

# ner_conditioned_re_output = """{"query-answer-entity triples": [
#     {
#       "question": "When was Radio City, India's first private FM radio station, started?",
#       "answer": "Radio City was started on 3 July 2001.",
#       "entities": ["Radio City", "India", "3 July 2001"]
#     },
#     {
#       "question": "What types of songs does Radio City play?",
#       "answer": "Radio City plays Hindi, English and regional songs.",
#       "entities": ["Radio City", "Hindi", "English"]
#     },
#     {
#       "question": "In which year did Radio City foray into New Media?",
#       "answer": "Radio City forayed into New Media in May 2008.",
#       "entities": ["Radio City", "May 2008"]
#     },
#     {
#       "question": "What is the name of the music portal launched by Radio City?",
#       "answer": "The music portal launched by Radio City is called PlanetRadiocity.com.",
#       "entities": ["Radio City", "PlanetRadiocity.com"]
#     },
#     {
#       "question": "What features does PlanetRadiocity.com offer?",
#       "answer": "PlanetRadiocity.com offers music related news, videos, songs, and other music-related features.",
#       "entities": ["PlanetRadiocity.com", "Radio City"]
#     },
#     {
#       "question": "Is PlanetRadiocity.com associated with Radio City?",
#       "answer": "Yes, PlanetRadiocity.com is associated with Radio City as it was launched by Radio City in May 2008.",
#       "entities": ["PlanetRadiocity.com", "Radio City", "May 2008"]
#     },
#     {
#       "question": "What is the significance of 3 July 2001 for Radio City?",
#       "answer": "3 July 2001 is significant for Radio City as it marks the start of India's first private FM radio station.",
#       "entities": ["Radio City", "India", "3 July 2001"]
#     },
#     {
#       "question": "Does Radio City cater to a multilingual audience?",
#       "answer": "Yes, Radio City caters to a multilingual audience by playing Hindi, English, and regional songs.",
#       "entities": ["Radio City", "Hindi", "English"]
#     },
#     {
#       "question": "What was Radio City's expansion strategy in May 2008?",
#       "answer": "Radio City's expansion strategy in May 2008 was the launch of a music portal, PlanetRadiocity.com.",
#       "entities": ["Radio City", "May 2008", "PlanetRadiocity.com"]
#     }
#   ]
# }
# """


prompt_template = [
    {"role": "system", "content": ner_conditioned_re_system},
    {"role": "user", "content": ner_conditioned_re_input},
    {"role": "assistant", "content": ner_conditioned_re_output},
    {"role": "user", "content": convert_format_to_template(original_string=ner_conditioned_re_frame, placeholder_mapping=None, static_values=None)}
]