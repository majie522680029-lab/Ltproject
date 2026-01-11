import json
import re
from dataclasses import dataclass
from typing import Dict, Any, List, TypedDict, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

from ..prompts import PromptTemplateManager
from ..utils.logging_utils import get_logger
from ..utils.llm_utils import fix_broken_generated_json, filter_invalid_triples, filter_invalid_qa_pairs, filter_invalid_qad_triples, filter_invalid_sentences
from ..utils.misc_utils import TripleRawOutput, NerRawOutput, QARawOutput, QADRawOutput, SentenceRawOutput, NerRawOutputV2
from ..llm.openai_gpt import CacheOpenAI

logger = get_logger(__name__)


class ChunkInfo(TypedDict):
    num_tokens: int
    content: str
    chunk_order: List[Tuple]
    full_doc_ids: List[str]

class OverlapOpenIeInfo(TypedDict):
    passage_one: str
    entity_list_one: List[str]
    passage_two: str
    entity_list_two: List[str]
    common_entity_list: List[str]


@dataclass
class LLMInput:
    chunk_id: str
    input_message: List[Dict]


def _extract_ner_from_response(real_response):
    pattern = r'\{[^{}]*"named_entities"\s*:\s*\[[^\]]*\][^{}]*\}'
    match = re.search(pattern, real_response, re.DOTALL)
    if match is None:
        # If pattern doesn't match, return an empty list
        return []
    return eval(match.group())["named_entities"]


class OpenIE:
    def __init__(self, llm_model: CacheOpenAI):
        # Init prompt template manager
        self.prompt_template_manager = PromptTemplateManager(role_mapping={"system": "system", "user": "user", "assistant": "assistant"})
        self.llm_model = llm_model

    def ner(self, chunk_key: str, passage: str) -> NerRawOutput:
        # PREPROCESSING
        ner_input_message = self.prompt_template_manager.render(name='ner', passage=passage)
        raw_response = ""
        metadata = {}
        try:
            # LLM INFERENCE
            raw_response, metadata, cache_hit = self.llm_model.infer(
                messages=ner_input_message,
            )
            metadata['cache_hit'] = cache_hit
            if metadata['finish_reason'] == 'length':
                real_response = fix_broken_generated_json(raw_response)
            else:
                real_response = raw_response
            extracted_entities = _extract_ner_from_response(real_response)
            unique_entities = list(dict.fromkeys(extracted_entities))

        except Exception as e:
            # For any other unexpected exceptions, log them and return with the error message
            logger.warning(e)
            metadata.update({'error': str(e)})
            return NerRawOutput(
                chunk_id=chunk_key,
                response=raw_response,  # Store the error message in metadata
                unique_entities=[],
                metadata=metadata  # Store the error message in metadata
            )

        return NerRawOutput(
            chunk_id=chunk_key,
            response=raw_response,
            unique_entities=unique_entities,
            metadata=metadata
        )

    def sentence(self, chunk_key: str, passage: str) -> SentenceRawOutput:

        def _extract_sentence_from_response(real_response):
            pattern = r'\{[^{}]*"sentences"\s*:\s*\[[^\]]*\][^{}]*\}'
            match = re.search(pattern, real_response, re.DOTALL)
            if match is None:
                # If pattern doesn't match, return an empty list
                return []
            return eval(match.group())["sentences"]

        # PREPROCESSING
        sentence_input_message = self.prompt_template_manager.render(name='sentence', passage=passage)
        raw_response = ""
        metadata = {}
        try:
            # LLM INFERENCE
            raw_response, metadata, cache_hit = self.llm_model.infer(
                messages=sentence_input_message,
            )
            metadata['cache_hit'] = cache_hit
            if metadata['finish_reason'] == 'length':
                real_response = fix_broken_generated_json(raw_response)
            else:
                real_response = raw_response
            extracted_sentences = _extract_sentence_from_response(real_response)
            valid_sentences = filter_invalid_sentences(sentences=extracted_sentences)

        except Exception as e:
            # For any other unexpected exceptions, log them and return with the error message
            logger.warning(e)
            metadata.update({'error': str(e)})
            return SentenceRawOutput(
                chunk_id=chunk_key,
                response=raw_response,  # Store the error message in metadata
                passage=passage,
                sentences=[],
                metadata=metadata  # Store the error message in metadata
            )

        return SentenceRawOutput(
            chunk_id=chunk_key,
            response=raw_response,
            passage=passage,
            sentences=valid_sentences,
            metadata=metadata
        )

    def ner_v2(self, chunk_key: str, passage:str, sentences: list[str]) -> NerRawOutputV2:
        # PREPROCESSING
        sentence_entity_list = []

        for sentence in sentences:

            ner_input_message = self.prompt_template_manager.render(name='ner_v2', sentence=sentence)
            raw_response = ""
            metadata = {}
            try:
                # LLM INFERENCE
                raw_response, metadata, cache_hit = self.llm_model.infer(
                    messages=ner_input_message,
                )
                metadata['cache_hit'] = cache_hit
                if metadata['finish_reason'] == 'length':
                    real_response = fix_broken_generated_json(raw_response)
                else:
                    real_response = raw_response
                sentence_entities = _extract_ner_from_response(real_response)
                sentence_entities = list(dict.fromkeys(sentence_entities))
                sentence_entity_list.append(sentence_entities)

            except Exception as e:
                # For any other unexpected exceptions, log them and return with the error message
                logger.warning(e)
                metadata.update({'error': str(e)})
                sentence_entities = []
                sentence_entity_list.append(sentence_entities)
                continue

        unique_entities = list(set(item for sentence_entities in sentence_entity_list for item in sentence_entities))
        return NerRawOutputV2(
                chunk_id=chunk_key,
                passage=passage,
                sentences=sentences,
                sentence_entity_list=sentence_entity_list,
                unique_entities=unique_entities
            )
    
    def ner_v3(self, chunk_key: str, passage: str, sentences: list[str]) -> NerRawOutputV2:
        # PREPROCESSING
        ner_input_message = self.prompt_template_manager.render(name='ner', passage=passage)
        raw_response = ""
        metadata = {}
        try:
            # LLM INFERENCE
            raw_response, metadata, cache_hit = self.llm_model.infer(
                messages=ner_input_message,
            )
            metadata['cache_hit'] = cache_hit
            if metadata['finish_reason'] == 'length':
                real_response = fix_broken_generated_json(raw_response)
            else:
                real_response = raw_response
            extracted_entities = _extract_ner_from_response(real_response)
            unique_entities = list(dict.fromkeys(extracted_entities))

        except Exception as e:
            # For any other unexpected exceptions, log them and return with the error message
            logger.warning(e)
            metadata.update({'error': str(e)})
            return NerRawOutputV2(
                chunk_id=chunk_key,
                passage=passage,
                sentences=sentences,
                sentence_entity_list=[[] for i in range(len(sentences))],
                unique_entities=[]
            )

        sentence_entity_list = []
        for sentence in sentences:
            entity_list = []
            for ent in unique_entities:
                if not isinstance(ent, str):
                    try:
                        ent = str(ent)
                    except:
                        continue
                if ent in sentence:
                    entity_list.append(ent)
            sentence_entity_list.append(entity_list)

        return NerRawOutputV2(
                chunk_id=chunk_key,
                passage=passage,
                sentences=sentences,
                sentence_entity_list=sentence_entity_list,
                unique_entities=unique_entities
            )

    def triple_extraction_v2(self, chunk_key: str, passage: str, sentences: list[str], sentence_entities: List[List[str]]) -> TripleRawOutput:
        def _extract_triples_from_response(real_response):
            pattern = r'\{[^{}]*"triples"\s*:\s*\[[^\]]*\][^{}]*\}'
            match = re.search(pattern, real_response, re.DOTALL)
            if match is None:
                # If pattern doesn't match, return an empty list
                return []
            return eval(match.group())["triples"]

        # PREPROCESSING
        messages = self.prompt_template_manager.render(
            name='triple_extraction',
            passage=passage,
            named_entity_json=json.dumps({"named_entities": named_entities})
        )

        raw_response = ""
        metadata = {}
        try:
            # LLM INFERENCE
            raw_response, metadata, cache_hit = self.llm_model.infer(
                messages=messages,
            )
            metadata['cache_hit'] = cache_hit
            if metadata['finish_reason'] == 'length':
                real_response = fix_broken_generated_json(raw_response)
            else:
                real_response = raw_response
            extracted_triples = _extract_triples_from_response(real_response)
            triplets = filter_invalid_triples(triples=extracted_triples)

        except Exception as e:
            logger.warning(f"Exception for chunk {chunk_key}: {e}")
            metadata.update({'error': str(e)})
            return TripleRawOutput(
                chunk_id=chunk_key,
                response=raw_response,
                metadata=metadata,
                triples=[]
            )

        # Success
        return TripleRawOutput(
            chunk_id=chunk_key,
            response=raw_response,
            metadata=metadata,
            triples=triplets
        )

    def triple_extraction(self, chunk_key: str, passage: str, named_entities: List[str]) -> TripleRawOutput:
        def _extract_triples_from_response(real_response):
            pattern = r'\{[^{}]*"triples"\s*:\s*\[[^\]]*\][^{}]*\}'
            match = re.search(pattern, real_response, re.DOTALL)
            if match is None:
                # If pattern doesn't match, return an empty list
                return []
            return eval(match.group())["triples"]

        # PREPROCESSING
        messages = self.prompt_template_manager.render(
            name='triple_extraction',
            passage=passage,
            named_entity_json=json.dumps({"named_entities": named_entities})
        )

        raw_response = ""
        metadata = {}
        try:
            # LLM INFERENCE
            raw_response, metadata, cache_hit = self.llm_model.infer(
                messages=messages,
            )
            metadata['cache_hit'] = cache_hit
            if metadata['finish_reason'] == 'length':
                real_response = fix_broken_generated_json(raw_response)
            else:
                real_response = raw_response
            extracted_triples = _extract_triples_from_response(real_response)
            triplets = filter_invalid_triples(triples=extracted_triples)

        except Exception as e:
            logger.warning(f"Exception for chunk {chunk_key}: {e}")
            metadata.update({'error': str(e)})
            return TripleRawOutput(
                chunk_id=chunk_key,
                response=raw_response,
                metadata=metadata,
                triples=[]
            )

        # Success
        return TripleRawOutput(
            chunk_id=chunk_key,
            response=raw_response,
            metadata=metadata,
            triples=triplets
        )

    def qa_extraction(self, chunk_key: str, passage: str, named_entities: List[str]) -> QARawOutput:
        def _extract_qa_from_response(real_response):
            pattern = r'\{[^{}]*"query-answer pairs"\s*:\s*\[[^\]]*\][^{}]*\}'
            match = re.search(pattern, real_response, re.DOTALL)
            if match is None:
                # If pattern doesn't match, return an empty list
                return []
            return eval(match.group())["query-answer pairs"]

        # PREPROCESSING
        messages = self.prompt_template_manager.render(
            name='qa_extraction',
            passage=passage,
            named_entity_json=json.dumps({"named_entities": named_entities})
        )

        raw_response = ""
        metadata = {}
        try:
            # LLM INFERENCE
            raw_response, metadata, cache_hit = self.llm_model.infer(
                messages=messages,
            )
            metadata['cache_hit'] = cache_hit
            if metadata['finish_reason'] == 'length':
                real_response = fix_broken_generated_json(raw_response)
            else:
                real_response = raw_response
            extracted_qa_pairs = _extract_qa_from_response(real_response)
            valid_qa_pairs = filter_invalid_qa_pairs(qa_pairs=extracted_qa_pairs)

        except Exception as e:
            logger.warning(f"Exception for chunk {chunk_key}: {e}")
            metadata.update({'error': str(e)})
            return QARawOutput(
                chunk_id=chunk_key,
                response=raw_response,
                metadata=metadata,
                qa_pairs=[]
            )

        # Success
        return QARawOutput(
            chunk_id=chunk_key,
            response=raw_response,
            metadata=metadata,
            qa_pairs=valid_qa_pairs
        )

    def multi_hop_qad_extraction(self, chunk_key_one: str, passage_one: str, named_entity_list_one: List[str], chunk_key_two: str, passage_two: str, named_entity_list_two: List[str], common_entity_list: List[str]) -> QADRawOutput:
        def _extract_multi_qad_from_response(real_response):
            pattern = r'\{[^{}]*"question-answer-doc triples"\s*:\s*\[[^\]]*\][^{}]*\}'
            match = re.search(pattern, real_response, re.DOTALL)
            if match is None:
                # If pattern doesn't match, return an empty list
                return []
            return eval(match.group())["question-answer-doc triples"]

        # PREPROCESSING
        messages = self.prompt_template_manager.render(
            name='two_hop_qa_extraction',
            passage_one=passage_one,
            entity_list_one=json.dumps(named_entity_list_one),
            passage_two=passage_two,
            entity_list_two=json.dumps(named_entity_list_two),
            common_entity_list=json.dumps(common_entity_list)
        )

        raw_response = ""
        metadata = {}

        try:
            # LLM INFERENCE
            raw_response, metadata, cache_hit = self.llm_model.infer(
                messages=messages,
            )

            metadata['cache_hit'] = cache_hit
            if metadata['finish_reason'] == 'length':
                real_response = fix_broken_generated_json(raw_response)
            else:
                real_response = raw_response
            extracted_qad_triples = _extract_multi_qad_from_response(real_response)
            valid_qad_triples = filter_invalid_qad_triples(extracted_qad_triples=extracted_qad_triples)

        except Exception as e:
            logger.warning(f"Exception for chunk {chunk_key_one} and chunk {chunk_key_two}: {e}")
            metadata.update({'error': str(e)})
            return QADRawOutput(
                chunk_id_one=chunk_key_one,
                passage_one=passage_one,
                chunk_id_two=chunk_key_two,
                passage_two=passage_two,
                response=raw_response,
                metadata=metadata,
                qad_triples=[]
            )

        # Success
        return QADRawOutput(
            chunk_id_one=chunk_key_one,
            passage_one=passage_one,
            chunk_id_two=chunk_key_two,
            passage_two=passage_two,
            response=raw_response,
            metadata=metadata,
            qad_triples=valid_qad_triples
        )

    def openie(self, chunk_key: str, passage: str) -> Dict[str, Any]:
        ner_output = self.ner(chunk_key=chunk_key, passage=passage)
        triple_output = self.triple_extraction(chunk_key=chunk_key, passage=passage, named_entities=ner_output.unique_entities)
        return {"ner": ner_output, "triplets": triple_output}

    def batch_openie(self, chunks: Dict[str, ChunkInfo], extract_qa=False) -> Tuple[Dict[str, NerRawOutput], Dict[str, TripleRawOutput]]:
        """
        Conduct batch OpenIE synchronously using multi-threading which includes NER and triple extraction.

        Args:
            chunks (Dict[str, ChunkInfo]): chunks to be incorporated into graph. Each key is a hashed chunk 
            and the corresponding value is the chunk info to insert.

        Returns:
            Tuple[Dict[str, NerRawOutput], Dict[str, TripleRawOutput]]:
                - A dict with keys as the chunk ids and values as the NER result instances.
                - A dict with keys as the chunk ids and values as the triple extraction result instances.
        """

        # Extract passages from the provided chunks
        chunk_passages = {chunk_key: chunk["content"] for chunk_key, chunk in chunks.items()}

        ner_results_list = []
        total_prompt_tokens = 0
        total_completion_tokens = 0
        num_cache_hit = 0

        with ThreadPoolExecutor() as executor:
            # Create NER futures for each chunk
            ner_futures = {
                executor.submit(self.ner, chunk_key, passage): chunk_key
                for chunk_key, passage in chunk_passages.items()
            }

            pbar = tqdm(as_completed(ner_futures), total=len(ner_futures), desc="NER")
            for future in pbar:
                result = future.result()
                ner_results_list.append(result)
                # Update metrics based on the metadata from the result
                metadata = result.metadata
                total_prompt_tokens += metadata.get('prompt_tokens', 0)
                total_completion_tokens += metadata.get('completion_tokens', 0)
                if metadata.get('cache_hit'):
                    num_cache_hit += 1

                pbar.set_postfix({
                    'total_prompt_tokens': total_prompt_tokens,
                    'total_completion_tokens': total_completion_tokens,
                    'num_cache_hit': num_cache_hit
                })

        triple_results_list = []
        total_prompt_tokens, total_completion_tokens, num_cache_hit = 0, 0, 0
        with ThreadPoolExecutor() as executor:
            # Create triple extraction futures for each chunk
            re_futures = {
                executor.submit(self.triple_extraction, ner_result.chunk_id,
                                chunk_passages[ner_result.chunk_id],
                                ner_result.unique_entities): ner_result.chunk_id
                for ner_result in ner_results_list
            }
            # Collect triple extraction results with progress bar
            pbar = tqdm(as_completed(re_futures), total=len(re_futures), desc="Extracting triples")
            for future in pbar:
                result = future.result()
                triple_results_list.append(result)
                metadata = result.metadata
                total_prompt_tokens += metadata.get('prompt_tokens', 0)
                total_completion_tokens += metadata.get('completion_tokens', 0)
                if metadata.get('cache_hit'):
                    num_cache_hit += 1
                pbar.set_postfix({
                    'total_prompt_tokens': total_prompt_tokens,
                    'total_completion_tokens': total_completion_tokens,
                    'num_cache_hit': num_cache_hit
                })
        
        ############ extract question answer pair for pretraining
        if extract_qa:
            qa_results_list = []
            total_prompt_tokens, total_completion_tokens, num_cache_hit = 0, 0, 0
            with ThreadPoolExecutor() as executor:
                # Create triple extraction futures for each chunk
                qa_futures = {
                    executor.submit(self.qa_extraction, ner_result.chunk_id,
                                    chunk_passages[ner_result.chunk_id],
                                    ner_result.unique_entities): ner_result.chunk_id
                    for ner_result in ner_results_list
                }
                # Collect triple extraction results with progress bar
                pbar = tqdm(as_completed(qa_futures), total=len(qa_futures), desc="Extracting QA pairs")
                for future in pbar:
                    result = future.result()
                    qa_results_list.append(result)
                    metadata = result.metadata
                    total_prompt_tokens += metadata.get('prompt_tokens', 0)
                    total_completion_tokens += metadata.get('completion_tokens', 0)
                    if metadata.get('cache_hit'):
                        num_cache_hit += 1
                    pbar.set_postfix({
                        'total_prompt_tokens': total_prompt_tokens,
                        'total_completion_tokens': total_completion_tokens,
                        'num_cache_hit': num_cache_hit
                    })
        if extract_qa:
            qa_results_dict = {res.chunk_id: res for res in qa_results_list}
        else:
            qa_results_dict = None


        ner_results_dict = {res.chunk_id: res for res in ner_results_list}
        triple_results_dict = {res.chunk_id: res for res in triple_results_list}

        return ner_results_dict, triple_results_dict, qa_results_dict

    def batch_openie_v2(self, chunks: Dict[str, ChunkInfo], extract_qa=False) -> Tuple[Dict[str, NerRawOutput], Dict[str, TripleRawOutput]]:
        """
        Conduct batch OpenIE synchronously using multi-threading which includes NER and triple extraction.

        Args:
            chunks (Dict[str, ChunkInfo]): chunks to be incorporated into graph. Each key is a hashed chunk 
            and the corresponding value is the chunk info to insert.

        Returns:
            Tuple[Dict[str, NerRawOutput], Dict[str, TripleRawOutput]]:
                - A dict with keys as the chunk ids and values as the NER result instances.
                - A dict with keys as the chunk ids and values as the triple extraction result instances.
        """

        # Extract passages from the provided chunks
        chunk_passages = {chunk_key: chunk["content"] for chunk_key, chunk in chunks.items()}

        sentence_results_list = []
        total_prompt_tokens = 0
        total_completion_tokens = 0
        num_cache_hit = 0

        with ThreadPoolExecutor() as executor:
            # Create NER futures for each chunk
            sentence_futures = {
                executor.submit(self.sentence, chunk_key, passage): chunk_key
                for chunk_key, passage in chunk_passages.items()
            }

            pbar = tqdm(as_completed(sentence_futures), total=len(sentence_futures), desc="Sentence")
            for future in pbar:
                result = future.result()
                sentence_results_list.append(result)
                # Update metrics based on the metadata from the result
                metadata = result.metadata
                total_prompt_tokens += metadata.get('prompt_tokens', 0)
                total_completion_tokens += metadata.get('completion_tokens', 0)
                if metadata.get('cache_hit'):
                    num_cache_hit += 1

                pbar.set_postfix({
                    'total_prompt_tokens': total_prompt_tokens,
                    'total_completion_tokens': total_completion_tokens,
                    'num_cache_hit': num_cache_hit
                })


        ner_v2_results_list = []
        total_prompt_tokens = 0
        total_completion_tokens = 0
        num_cache_hit = 0

        with ThreadPoolExecutor() as executor:
            # Create NER futures for each chunk
            ner_v2_futures = {
                executor.submit(self.ner_v2, sentence_result.chunk_id, sentence_result.passage, sentence_result.sentences): sentence_result.chunk_id
                for sentence_result in sentence_results_list
            }

            pbar = tqdm(as_completed(ner_v2_futures), total=len(ner_v2_futures), desc="NER_V2")
            for future in pbar:
                result = future.result()
                ner_v2_results_list.append(result)
                # Update metrics based on the metadata from the result
                total_prompt_tokens += metadata.get('prompt_tokens', 0)
                total_completion_tokens += metadata.get('completion_tokens', 0)
                if metadata.get('cache_hit'):
                    num_cache_hit += 1

                pbar.set_postfix({
                    'total_prompt_tokens': total_prompt_tokens,
                    'total_completion_tokens': total_completion_tokens,
                    'num_cache_hit': num_cache_hit
                })

        
        
        
        triple_results_list = []
        total_prompt_tokens, total_completion_tokens, num_cache_hit = 0, 0, 0
        with ThreadPoolExecutor() as executor:
            # Create triple extraction futures for each chunk
            re_futures = {
                executor.submit(self.triple_extraction, ner_v2_result.chunk_id,
                                chunk_passages[ner_v2_result.chunk_id],
                                ner_v2_result.unique_entities): ner_v2_result.chunk_id
                for ner_v2_result in ner_v2_results_list
            }
            # Collect triple extraction results with progress bar
            pbar = tqdm(as_completed(re_futures), total=len(re_futures), desc="Extracting triples")
            for future in pbar:
                result = future.result()
                triple_results_list.append(result)
                metadata = result.metadata
                total_prompt_tokens += metadata.get('prompt_tokens', 0)
                total_completion_tokens += metadata.get('completion_tokens', 0)
                if metadata.get('cache_hit'):
                    num_cache_hit += 1
                pbar.set_postfix({
                    'total_prompt_tokens': total_prompt_tokens,
                    'total_completion_tokens': total_completion_tokens,
                    'num_cache_hit': num_cache_hit
                })
        
        ############ extract question answer pair for pretraining
        if extract_qa:
            qa_results_list = []
            total_prompt_tokens, total_completion_tokens, num_cache_hit = 0, 0, 0
            with ThreadPoolExecutor() as executor:
                # Create triple extraction futures for each chunk
                qa_futures = {
                    executor.submit(self.qa_extraction, ner_v2_result.chunk_id,
                                    chunk_passages[ner_v2_result.chunk_id],
                                    ner_v2_result.unique_entities): ner_v2_result.chunk_id
                    for ner_v2_result in ner_v2_results_list
                }
                # Collect triple extraction results with progress bar
                pbar = tqdm(as_completed(qa_futures), total=len(qa_futures), desc="Extracting QA pairs")
                for future in pbar:
                    result = future.result()
                    qa_results_list.append(result)
                    metadata = result.metadata
                    total_prompt_tokens += metadata.get('prompt_tokens', 0)
                    total_completion_tokens += metadata.get('completion_tokens', 0)
                    if metadata.get('cache_hit'):
                        num_cache_hit += 1
                    pbar.set_postfix({
                        'total_prompt_tokens': total_prompt_tokens,
                        'total_completion_tokens': total_completion_tokens,
                        'num_cache_hit': num_cache_hit
                    })
        if extract_qa:
            qa_results_dict = {res.chunk_id: res for res in qa_results_list}
        else:
            qa_results_dict = None


        sentence_results_dict = {res.chunk_id: res for res in sentence_results_list}
        ner_v2_results_dict = {res.chunk_id: res for res in ner_v2_results_list}
        triple_results_dict = {res.chunk_id: res for res in triple_results_list}

        return sentence_results_dict, ner_v2_results_dict, triple_results_dict, qa_results_dict

    def batch_openie_v3(self, chunks: Dict[str, ChunkInfo], extract_qa=False):
        # Extract passages from the provided chunks
        chunk_passages = {chunk_key: chunk["content"] for chunk_key, chunk in chunks.items()}

        sentence_results_list = []
        total_prompt_tokens = 0
        total_completion_tokens = 0
        num_cache_hit = 0

        with ThreadPoolExecutor() as executor:
            # Create NER futures for each chunk
            sentence_futures = {
                executor.submit(self.sentence, chunk_key, passage): chunk_key
                for chunk_key, passage in chunk_passages.items()
            }

            pbar = tqdm(as_completed(sentence_futures), total=len(sentence_futures), desc="Sentence")
            for future in pbar:
                result = future.result()
                sentence_results_list.append(result)
                # Update metrics based on the metadata from the result
                metadata = result.metadata
                total_prompt_tokens += metadata.get('prompt_tokens', 0)
                total_completion_tokens += metadata.get('completion_tokens', 0)
                if metadata.get('cache_hit'):
                    num_cache_hit += 1

                pbar.set_postfix({
                    'total_prompt_tokens': total_prompt_tokens,
                    'total_completion_tokens': total_completion_tokens,
                    'num_cache_hit': num_cache_hit
                })


        ner_v3_results_list = []
        total_prompt_tokens = 0
        total_completion_tokens = 0
        num_cache_hit = 0

        with ThreadPoolExecutor() as executor:
            # Create NER futures for each chunk
            ner_v3_futures = {
                executor.submit(self.ner_v3, sentence_result.chunk_id, sentence_result.passage, sentence_result.sentences): sentence_result.chunk_id
                for sentence_result in sentence_results_list
            }

            pbar = tqdm(as_completed(ner_v3_futures), total=len(ner_v3_futures), desc="NER_V3")
            for future in pbar:
                result = future.result()
                ner_v3_results_list.append(result)
                # Update metrics based on the metadata from the result
                total_prompt_tokens += metadata.get('prompt_tokens', 0)
                total_completion_tokens += metadata.get('completion_tokens', 0)
                if metadata.get('cache_hit'):
                    num_cache_hit += 1

                pbar.set_postfix({
                    'total_prompt_tokens': total_prompt_tokens,
                    'total_completion_tokens': total_completion_tokens,
                    'num_cache_hit': num_cache_hit
                })

        
        
        
        triple_results_list = []
        total_prompt_tokens, total_completion_tokens, num_cache_hit = 0, 0, 0
        with ThreadPoolExecutor() as executor:
            # Create triple extraction futures for each chunk
            re_futures = {
                executor.submit(self.triple_extraction, ner_v3_result.chunk_id,
                                chunk_passages[ner_v3_result.chunk_id],
                                ner_v3_result.unique_entities): ner_v3_result.chunk_id
                for ner_v3_result in ner_v3_results_list
            }
            # Collect triple extraction results with progress bar
            pbar = tqdm(as_completed(re_futures), total=len(re_futures), desc="Extracting triples")
            for future in pbar:
                result = future.result()
                triple_results_list.append(result)
                metadata = result.metadata
                total_prompt_tokens += metadata.get('prompt_tokens', 0)
                total_completion_tokens += metadata.get('completion_tokens', 0)
                if metadata.get('cache_hit'):
                    num_cache_hit += 1
                pbar.set_postfix({
                    'total_prompt_tokens': total_prompt_tokens,
                    'total_completion_tokens': total_completion_tokens,
                    'num_cache_hit': num_cache_hit
                })
        
        ############ extract question answer pair for pretraining
        if extract_qa:
            qa_results_list = []
            total_prompt_tokens, total_completion_tokens, num_cache_hit = 0, 0, 0
            with ThreadPoolExecutor() as executor:
                # Create triple extraction futures for each chunk
                qa_futures = {
                    executor.submit(self.qa_extraction, ner_v3_result.chunk_id,
                                    chunk_passages[ner_v3_result.chunk_id],
                                    ner_v3_result.unique_entities): ner_v3_result.chunk_id
                    for ner_v3_result in ner_v3_results_list
                }
                # Collect triple extraction results with progress bar
                pbar = tqdm(as_completed(qa_futures), total=len(qa_futures), desc="Extracting QA pairs")
                for future in pbar:
                    result = future.result()
                    qa_results_list.append(result)
                    metadata = result.metadata
                    total_prompt_tokens += metadata.get('prompt_tokens', 0)
                    total_completion_tokens += metadata.get('completion_tokens', 0)
                    if metadata.get('cache_hit'):
                        num_cache_hit += 1
                    pbar.set_postfix({
                        'total_prompt_tokens': total_prompt_tokens,
                        'total_completion_tokens': total_completion_tokens,
                        'num_cache_hit': num_cache_hit
                    })
        if extract_qa:
            qa_results_dict = {res.chunk_id: res for res in qa_results_list}
        else:
            qa_results_dict = None


        sentence_results_dict = {res.chunk_id: res for res in sentence_results_list}
        ner_v3_results_dict = {res.chunk_id: res for res in ner_v3_results_list}
        triple_results_dict = {res.chunk_id: res for res in triple_results_list}

        return sentence_results_dict, ner_v3_results_dict, triple_results_dict, qa_results_dict

    def batch_multi_hop_qa_openie(self, overlap_openie_dict):

        qad_results_list = []
        total_prompt_tokens = 0
        total_completion_tokens = 0
        num_cache_hit = 0

        with ThreadPoolExecutor() as executor:
            # Create NER futures for each chunk
            qad_futures = {
                executor.submit(self.multi_hop_qad_extraction, overlap_openie_info["passage_id_one"], overlap_openie_info["passage_one"], overlap_openie_info["entity_list_one"], overlap_openie_info["passage_id_two"], overlap_openie_info["passage_two"], overlap_openie_info["entity_list_two"], overlap_openie_info["common_entity_list"]): key
                for key, overlap_openie_info in overlap_openie_dict.items()
            }

            pbar = tqdm(as_completed(qad_futures), total=len(qad_futures), desc="Question-Answer-Doc Triples")
            for future in pbar:
                result = future.result()
                if len(result.qad_triples) == 0:
                    continue
                qad_results_list.append(result)
                # Update metrics based on the metadata from the result
                metadata = result.metadata
                total_prompt_tokens += metadata.get('prompt_tokens', 0)
                total_completion_tokens += metadata.get('completion_tokens', 0)
                if metadata.get('cache_hit'):
                    num_cache_hit += 1

                pbar.set_postfix({
                    'total_prompt_tokens': total_prompt_tokens,
                    'total_completion_tokens': total_completion_tokens,
                    'num_cache_hit': num_cache_hit
                })

        qad_results_dict = {}
        for qad_result in qad_results_list:
            passage_key_one = qad_result.chunk_id_one
            passage_key_two = qad_result.chunk_id_two
            passage_one = qad_result.passage_one
            passage_two = qad_result.passage_two
            qad_triples = qad_result.qad_triples

            key = passage_key_one + "-overlap-" + passage_key_two

            # for qad in qad_triples:
            #     qad["gold_docs"] = []
            #     doc_ids = qad["doc"].strip().split(",")                
            #     for doc_id in doc_ids:
            #         if int(doc_id) == 0:
            #             qad["gold_docs"].append(passage_one)
            #         elif int(doc_id) == 1:
            #             qad["gold_docs"].append(passage_two)
            #         else:
            #             logger.warning(f"Error Label Extracted, Key is: {key}, Doc is: {qad}")

            qad_results_dict[key] = {
                        "passage_id_one": passage_key_one,
                        "passage_one": passage_one,
                        "passage_id_two": passage_key_two,
                        "passage_two": passage_two,
                        "extracted_question_answer_doc_triples": qad_triples
                        }

        return qad_results_dict