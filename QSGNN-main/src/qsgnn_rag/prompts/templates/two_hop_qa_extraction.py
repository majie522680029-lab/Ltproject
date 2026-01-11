from .ner import one_shot_ner_paragraph, one_shot_ner_output
from ...utils.llm_utils import convert_format_to_template

ner_conditioned_re_system = """Your task is to construct several 2-hop question-answer pairs from the given passages with respond to a entity lists.
Respond with a JSON list of generated question-answer-doc triples, with each question is a 2-hop question asking indirectly about one specific information of an entity and the answer is either based on two passages or based on two descriptions of one specific passage.

I will provide:
- Two passages each with a entity list where the entity in the list can be found in the passage.
- A common entity list where each entity in the list can be found in both two passages.

Pay attention to the following requirements:
- Each question should ask about one entity in 2-hop way, meaning the answer can not be found directly but need to be found indirectly through the bridge of one other entity(common or uncommon).
- Each answer should based on the fact proposed in the passages and the supported passages should be given as number.
- The respond JSON list should have key as "question-answer-doc triples" and value contains: i) question: the generated 2-hop question, ii) answer: the answer to the question, iii) doc: the string contains all the the index number of the passage split by "," (note that index start with 0 and can only be 0 or 1!)
- Clearly resolve pronouns to their specific names to maintain clarity.

"""


ner_conditioned_re_frame = """Convert the passages, entity lists wiht a common entity list into a JSON dict
passage_one:
```
{passage_one}
```
entity_list_one:
```
{entity_list_one}
```
passage_two:
```
{passage_two}
```
entity_list_two:
```
{entity_list_two}
```
common_entity_list:
```
{common_entity_list}
```
"""

passage_one_input = """FC Barcelona
Barcelona is the only European club to have played continental football every season since 1955, and one of three clubs to have never been relegated from La Liga, along with Athletic Bilbao and Real Madrid. In 2009, Barcelona became the first club in Spain to win the treble consisting of La Liga, Copa del Rey, and the Champions League. That same year, it also became the first football club ever to win six out of six competitions in a single year, thus completing the sextuple, comprising the aforementioned treble and the Spanish Super Cup, UEFA Super Cup and FIFA Club World Cup. In the 2014–15 season, Barcelona won another historic treble, making them the first club in European football to win the treble twice."""

entity_list_one_input = """['UEFA Super Cup', 'Champions League', 'Copa del Rey', 'FIFA Club World Cup', 'Spain', 'Barcelona', 'FC Barcelona', 'Spanish Super Cup', 'Athletic Bilbao', 'Real Madrid', 'La Liga']"""



passage_two_input = """FC Barcelona
It was announced in summer of 2012 that Tito Vilanova, assistant manager at FC Barcelona, would take over from Pep Guardiola as manager. Following his appointment, Barcelona went on an incredible run that saw them hold the top spot on the league table for the entire season, recording only two losses and amassing 100 points. Their top scorer once again was Lionel Messi, who scored 46 goals in the League, including two hat-tricks. On 11 May 2013 Barcelona were crowned as the Spanish football champions for the 22nd time, still with four games left to play. Ultimately Barcelona ended the season 15 points clear of rivals Real Madrid, despite losing 2–1 to them at the beginning of March. They reached the semifinal stage of both the Copa del Rey and the Champions League, going out to Real Madrid and Bayern Munich respectively. On 19 July, it was announced that Vilanova was resigning as Barcelona manager because his throat cancer had returned, and he would be receiving treatment for the second time after a three-month medical leave in December 2012."""

entity_list_two_input = """['December 2012', 'May 2013', 'Lionel Messi', 'Bayern Munich', 'Champions League', 'Copa del Rey', 'FC Barcelona', 'Pep Guardiola', 'Spanish', 'Tito Vilanova', 'Real Madrid', 'July']"""

common_entity_list_input = """['Real Madrid', 'Champions League', 'Copa del Rey', 'FC Barcelona']"""

ner_conditioned_re_input = ner_conditioned_re_frame.format(passage_one=passage_one_input, entity_list_one=entity_list_one_input, passage_two=passage_two_input, entity_list_two=entity_list_two_input, common_entity_list=common_entity_list_input)


########### example 1
# """Convert the passages, entity lists wiht a common entity list into a JSON dict
# passage_one:
# ```
# FC Barcelona
# Barcelona is the only European club to have played continental football every season since 1955, and one of three clubs to have never been relegated from La Liga, along with Athletic Bilbao and Real Madrid. In 2009, Barcelona became the first club in Spain to win the treble consisting of La Liga, Copa del Rey, and the Champions League. That same year, it also became the first football club ever to win six out of six competitions in a single year, thus completing the sextuple, comprising the aforementioned treble and the Spanish Super Cup, UEFA Super Cup and FIFA Club World Cup. In the 2014–15 season, Barcelona won another historic treble, making them the first club in European football to win the treble twice.
# ```
# entity_list_one:
# ```
# ['UEFA Super Cup', 'Champions League', 'Copa del Rey', 'FIFA Club World Cup', 'Spain', 'Barcelona', 'FC Barcelona', 'Spanish Super Cup', 'Athletic Bilbao', 'Real Madrid', 'La Liga']
# ```
# passage_two:
# ```
# FC Barcelona
# It was announced in summer of 2012 that Tito Vilanova, assistant manager at FC Barcelona, would take over from Pep Guardiola as manager. Following his appointment, Barcelona went on an incredible run that saw them hold the top spot on the league table for the entire season, recording only two losses and amassing 100 points. Their top scorer once again was Lionel Messi, who scored 46 goals in the League, including two hat-tricks. On 11 May 2013 Barcelona were crowned as the Spanish football champions for the 22nd time, still with four games left to play. Ultimately Barcelona ended the season 15 points clear of rivals Real Madrid, despite losing 2–1 to them at the beginning of March. They reached the semifinal stage of both the Copa del Rey and the Champions League, going out to Real Madrid and Bayern Munich respectively. On 19 July, it was announced that Vilanova was resigning as Barcelona manager because his throat cancer had returned, and he would be receiving treatment for the second time after a three-month medical leave in December 2012.
# ```
# entity_list_two:
# ```
# ['December 2012', 'May 2013', 'Lionel Messi', 'Bayern Munich', 'Champions League', 'Copa del Rey', 'FC Barcelona', 'Pep Guardiola', 'Spanish', 'Tito Vilanova', 'Real Madrid', 'July']
# ```
# common_entity_list:
# ```
# ['Real Madrid', 'Champions League', 'Copa del Rey', 'FC Barcelona']
# ```
# """

# {
#   "question-answer-doc triples": [
#     {
#       "question": "Which competition did FC Barcelona win in 2009 that made them the first club in Spain to achieve a specific historic feat?",
#       "answer": "FC Barcelona won the treble consisting of La Liga, Copa del Rey, and the Champions League in 2009, becoming the first club in Spain to achieve this feat.",
#       "doc": [0]
#     },
#     {
#       "question": "Who was the manager of FC Barcelona when they won the Spanish football championship in May 2013?",
#       "answer": "Tito Vilanova was the manager of FC Barcelona when they won the Spanish football championship in May 2013.",
#       "doc": [1]
#     },
#     {
#       "question": "Which player was the top scorer for FC Barcelona in the 2014–15 season when they won the historic treble for the second time?",
#       "answer": "Lionel Messi was the top scorer for FC Barcelona in the 2014–15 season when they won the historic treble for the second time.",
#       "doc": "0,1"
#     },
#     {
#       "question": "What was the reason behind Tito Vilanova's resignation as FC Barcelona manager in July 2013?",
#       "answer": "Tito Vilanova resigned as FC Barcelona manager because his throat cancer had returned and he needed to receive treatment for the second time.",
#       "doc": [1]
#     },
#     {
#       "question": "Which team did FC Barcelona lose to in the semifinal of the Champions League in the 2012–13 season?",
#       "answer": "FC Barcelona lost to Bayern Munich in the semifinal of the Champions League in the 2012–13 season.",
#       "doc": [1]
#     },
#     {
#       "question": "How many goals did Lionel Messi score in the League during the 2012–13 season for FC Barcelona?",
#       "answer": "Lionel Messi scored 46 goals in the League during the 2012–13 season for FC Barcelona.",
#       "doc": [1]
#     },
#     {
#       "question": "Which two clubs, along with FC Barcelona, have never been relegated from La Liga?",
#       "answer": "Athletic Bilbao and Real Madrid are the two clubs, along with FC Barcelona, that have never been relegated from La Liga.",
#       "doc": [0]
#     },
#     {
#       "question": "What was the final point difference between FC Barcelona and Real Madrid at the end of the 2012–13 season?",
#       "answer": "FC Barcelona ended the 2012–13 season 15 points clear of Real Madrid.",
#       "doc": [1]
#     }
#   ]
# }
###########

# passage_one_input = """FC Barcelona
# Barcelona is the only European club to have played continental football every season since 1955, and one of three clubs to have never been relegated from La Liga, along with Athletic Bilbao and Real Madrid. In 2009, Barcelona became the first club in Spain to win the treble consisting of La Liga, Copa del Rey, and the Champions League. That same year, it also became the first football club ever to win six out of six competitions in a single year, thus completing the sextuple, comprising the aforementioned treble and the Spanish Super Cup, UEFA Super Cup and FIFA Club World Cup. In the 2014–15 season, Barcelona won another historic treble, making them the first club in European football to win the treble twice."""

# entity_list_one_input = """['UEFA Super Cup', 'Champions League', 'Copa del Rey', 'FIFA Club World Cup', 'Spain', 'Barcelona', 'FC Barcelona', 'Spanish Super Cup', 'Athletic Bilbao', 'Real Madrid', 'La Liga']"""

# passage_two_input = """FC Barcelona
# It was announced in summer of 2012 that Tito Vilanova, assistant manager at FC Barcelona, would take over from Pep Guardiola as manager. Following his appointment, Barcelona went on an incredible run that saw them hold the top spot on the league table for the entire season, recording only two losses and amassing 100 points. Their top scorer once again was Lionel Messi, who scored 46 goals in the League, including two hat-tricks. On 11 May 2013 Barcelona were crowned as the Spanish football champions for the 22nd time, still with four games left to play. Ultimately Barcelona ended the season 15 points clear of rivals Real Madrid, despite losing 2–1 to them at the beginning of March. They reached the semifinal stage of both the Copa del Rey and the Champions League, going out to Real Madrid and Bayern Munich respectively. On 19 July, it was announced that Vilanova was resigning as Barcelona manager because his throat cancer had returned, and he would be receiving treatment for the second time after a three-month medical leave in December 2012."""

# entity_list_two_input = """['December 2012', 'May 2013', 'Lionel Messi', 'Bayern Munich', 'Champions League', 'Copa del Rey', 'FC Barcelona', 'Pep Guardiola', 'Spanish', 'Tito Vilanova', 'Real Madrid', 'July']"""

# common_entity_list_input = """['Real Madrid', 'Champions League', 'Copa del Rey', 'FC Barcelona']"""

# ner_conditioned_re_input = ner_conditioned_re_frame.format(passage_one=passage_one_input, entity_list_one=entity_list_one_input, passage_two=passage_two_input, entity_list_two=entity_list_two_input, common_entity_list=common_entity_list_input)

ner_conditioned_re_output = """{"question-answer-doc triples": [
      {
        "question": "Which competition did FC Barcelona win in 2009 that made them the first club in Spain to achieve a specific historic feat?",
        "answer": "FC Barcelona won the treble consisting of La Liga, Copa del Rey, and the Champions League in 2009, becoming the first club in Spain to achieve this feat.",
        "doc": "0"
      },
      {
        "question": "Who was the manager of FC Barcelona when they won the Spanish football championship in May 2013?",
        "answer": "Tito Vilanova was the manager of FC Barcelona when they won the Spanish football championship in May 2013.",
        "doc": "1"
      },
      {
        "question": "Which player was the top scorer for FC Barcelona in the 2014–15 season when they won the historic treble for the second time?",
        "answer": "Lionel Messi was the top scorer for FC Barcelona in the 2014–15 season when they won the historic treble for the second time.",
        "doc": "0,1"
      },
      {
        "question": "What was the reason behind Tito Vilanova's resignation as FC Barcelona manager in July 2013?",
        "answer": "Tito Vilanova resigned as FC Barcelona manager because his throat cancer had returned and he needed to receive treatment for the second time.",
        "doc": "1"
      },
      {
        "question": "Which team did FC Barcelona lose to in the semifinal of the Champions League in the 2012–13 season?",
        "answer": "FC Barcelona lost to Bayern Munich in the semifinal of the Champions League in the 2012–13 season.",
        "doc": "1"
      },
      {
        "question": "How many goals did Lionel Messi score in the League during the 2012–13 season for FC Barcelona?",
        "answer": "Lionel Messi scored 46 goals in the League during the 2012–13 season for FC Barcelona.",
        "doc": "1"
      },
      {
        "question": "Which two clubs, along with FC Barcelona, have never been relegated from La Liga?",
        "answer": "Athletic Bilbao and Real Madrid are the two clubs, along with FC Barcelona, that have never been relegated from La Liga.",
        "doc": "0"
      },
      {
        "question": "What was the final point difference between FC Barcelona and Real Madrid at the end of the 2012–13 season?",
        "answer": "FC Barcelona ended the 2012–13 season 15 points clear of Real Madrid.",
        "doc": "1"
      }
  ]
}
"""



prompt_template = [
    {"role": "system", "content": ner_conditioned_re_system},
    {"role": "user", "content": ner_conditioned_re_input},
    {"role": "assistant", "content": ner_conditioned_re_output},
    {"role": "user", "content": convert_format_to_template(original_string=ner_conditioned_re_frame, placeholder_mapping=None, static_values=None)}
]