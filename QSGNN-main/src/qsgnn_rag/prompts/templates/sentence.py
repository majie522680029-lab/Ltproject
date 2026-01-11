# chunk_system = """Your task is to extract sentences and named entities from the given paragraph.  
# Respond with a JSON list of dictionary, each dictionary has two keys one is "sentence_list" and the other is "sentence_entity_list.

# Note:
# - sentence_list is a list of sentences extracted from paragraph.
# - sentence_entity_list is a list of named entity lists, where each named entity list is extracted from the sentence in sentence_list with the same index.
# - the length of sentences and entities must be same.
# """

chunk_system = """Your task is to extract sentences from the given paragraph.  
Respond with a JSON list of sentences.
"""

one_shot_chunk_paragraph = """Radio City
Radio City is India's first private FM radio station and was started on 3 July 2001.
It plays Hindi, English and regional songs.
Radio City recently forayed into New Media in May 2008 with the launch of a music portal - PlanetRadiocity.com that offers music related news, videos, songs, and other music-related features."""


one_shot_chunk_output = """{"sentences": [
    "Radio City is India's first private FM radio station and was started on 3 July 2001.",
    "It plays Hindi, English and regional songs.",
    "Radio City recently forayed into New Media in May 2008 with the launch of a music portal - PlanetRadiocity.com that offers music related news, videos, songs, and other music-related features."
  ]
}
"""


prompt_template = [
    {"role": "system", "content": chunk_system},
    {"role": "user", "content": one_shot_chunk_paragraph},
    {"role": "assistant", "content": one_shot_chunk_output},
    {"role": "user", "content": "${passage}"}
]